"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from rlvr.prompting import prompt_hash

_DIGITS = "0123456789"
_SPACES = " \t\n\r\f\v"
_OPS = "+-*"
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------

def _tokenize(expr: str) -> list[tuple[str, object]]:
    """Tách chuỗi thành token ("num", int) | ("op", ch) | ("(", None) | (")", None).

    Dấu "-" ở vị trí toán hạng phải đứng liền trước chữ số và trở thành literal âm.
    """
    tokens: list[tuple[str, object]] = []
    i, n = 0, len(expr)
    expect_operand = True
    while i < n:
        ch = expr[i]
        if ch in _SPACES:
            i += 1
            continue
        if expect_operand:
            if ch == "(":
                tokens.append(("(", None))
                i += 1
                continue
            sign = ""
            if ch == "-":
                if i + 1 < n and expr[i + 1] in _DIGITS:
                    sign = "-"
                    i += 1
                else:
                    raise ValueError(f"Dấu âm phải đứng liền trước số: {expr!r}")
            j = i
            while j < n and expr[j] in _DIGITS:
                j += 1
            if j == i:
                raise ValueError(f"Thiếu toán hạng tại vị trí {i}: {expr!r}")
            tokens.append(("num", int(sign + expr[i:j])))
            i = j
            expect_operand = False
        else:
            if ch == ")":
                tokens.append((")", None))
                i += 1
            elif ch in _OPS:
                tokens.append(("op", ch))
                i += 1
                expect_operand = True
            else:
                raise ValueError(f"Ký tự không hợp lệ {ch!r}: {expr!r}")
    if expect_operand:
        raise ValueError(f"Biểu thức kết thúc thiếu toán hạng: {expr!r}")
    return tokens


class _Parser:
    """Recursive-descent parser: expr := term (('+'|'-') term)*, term := atom ('*' atom)*."""

    def __init__(self, tokens, source):
        self.tokens = tokens
        self.pos = 0
        self.source = source

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else (None, None)

    def take(self):
        token = self.peek()
        self.pos += 1
        return token

    def parse(self):
        node = self.expr()
        if self.pos != len(self.tokens):
            raise ValueError(f"Thừa token sau biểu thức: {self.source!r}")
        return node

    def expr(self):
        node = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            _, op = self.take()
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.atom()
        while self.peek() == ("op", "*"):
            self.take()
            node = ("*", node, self.atom())
        return node

    def atom(self):
        kind, value = self.take()
        if kind == "num":
            return value
        if kind == "(":
            node = self.expr()
            if self.take()[0] != ")":
                raise ValueError(f"Thiếu ngoặc đóng: {self.source!r}")
            return node
        raise ValueError(f"Cú pháp sai: {self.source!r}")


def _canonical(node) -> str:
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    a, b = _canonical(left), _canonical(right)
    if op in "+*" and b < a:
        a, b = b, a
    return f"({a}{op}{b})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    tokens = _tokenize(expr)
    # Ngoặc phải cân bằng trước khi parse để báo lỗi rõ ràng.
    depth = 0
    for kind, _ in tokens:
        depth += kind == "("
        depth -= kind == ")"
        if depth < 0:
            raise ValueError(f"Ngoặc đóng thừa: {expr!r}")
    if depth:
        raise ValueError(f"Ngoặc không cân bằng: {expr!r}")
    return _canonical(_Parser(tokens, expr).parse())


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _validate_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict")
    if not _nonempty_str(row.get("id")):
        raise ValueError(f"id sai: {row.get('id')!r}")
    if not _nonempty_str(row.get("family")):
        raise ValueError(f"family sai ở {row['id']}")
    if not isinstance(row.get("expr"), str):
        raise ValueError(f"expr sai ở {row['id']}")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
        raise ValueError(f"prompt sai ở {row['id']}")
    if row.get("split") not in _SPLITS:
        raise ValueError(f"split sai ở {row['id']}: {row.get('split')!r}")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách")
    if isinstance(heldout_families, str) or not all(_nonempty_str(f) for f in heldout_families):
        raise ValueError("heldout_families phải là tập tên họ")
    heldout = set(heldout_families)

    prepared = []
    for row in rows:
        _validate_row(row)
        if row["family"] in heldout:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"Họ {row['family']} không thuộc held-out nhưng có split heldout: {row['id']}")
        # Tính fingerprint và hash sớm để dữ liệu sai báo lỗi kể cả khi dòng bị bỏ.
        fingerprint = expr_fingerprint(row["expr"])
        digest = prompt_hash(row["prompt"])
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append(((row["id"], _SPLIT_PRIORITY[target], canonical), target, digest, fingerprint, row))

    prepared.sort(key=lambda item: item[0])
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    result: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    for (task_id, _, _), target, digest, fingerprint, row in prepared:
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_prints.add(fingerprint)
        result[target].append(copy.deepcopy(row))
    return result


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError(f"p phải là số thực: {p!r}")
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"p ngoài [0, 1]: {p!r}")
    if not _is_int(G) or G < 1:
        raise ValueError(f"G phải là int >= 1: {G!r}")
    if G == 1 or p in (0, 1):
        return 1.0
    p = float(p)
    return float(p ** G + (1.0 - p) ** G)


def _index_passrates(passrates) -> dict[str, dict]:
    """Kiểm từng dòng passrate và trả dict id -> dòng. ID trùng gây ValueError."""
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict")
        task_id, family, c = row.get("id"), row.get("family"), row.get("c")
        if not _nonempty_str(task_id) or not _nonempty_str(family):
            raise ValueError(f"id hoặc family sai: {row!r}")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c sai ở {task_id}: {c!r}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8 ở {task_id}")
        if task_id in by_id:
            raise ValueError(f"ID trùng: {task_id}")
        by_id[task_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError(f"n phải là int không âm: {n!r}")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError(f"lo, hi phải thỏa 0 <= lo <= hi <= 8: {lo!r}, {hi!r}")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    by_id = _index_passrates(passrates)

    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    cursors = {family: 0 for family in queues}
    selected: list[str] = []
    while len(selected) < n:
        for family in sorted(queues):
            if cursors[family] < len(queues[family]):
                selected.append(queues[family][cursors[family]])
                cursors[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _index_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError(f"G phải là int >= 1: {G!r}")
    if not isinstance(ids, (list, tuple)) or not all(isinstance(i, str) for i in ids):
        raise ValueError("ids phải là danh sách str")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có ID lặp")
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"Thiếu ID trong passrates: {missing[:5]}")
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(by_id[i]["c"] / 8, G) for i in ids) / len(ids)
