"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError(f"Cần 1 <= k <= n và 0 <= c <= n: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID, ít nhất một ID")
    if not all(_nonempty_str(i) for i in ids):
        raise ValueError("ID phải là str khác rỗng")
    if not all(_is_real(a[i]) and _is_real(b[i]) for i in ids):
        raise ValueError("a và b phải chứa số hữu hạn")
    if not all(_nonempty_str(families[i]) for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng")
    if not _is_int(iters) or iters < 1:
        raise ValueError(f"iters phải là int dương: {iters!r}")
    if not _is_int(seed):
        raise ValueError(f"seed phải là int: {seed!r}")

    delta = {i: a[i] - b[i] for i in ids}
    strata: dict[str, list[float]] = {}
    for i in sorted(ids):
        strata.setdefault(families[i], []).append(delta[i])
    groups = [strata[name] for name in sorted(strata)]
    total = len(ids)

    rng = random.Random(seed)
    round_means = []
    for _ in range(iters):
        drawn = []
        for group in groups:
            m = len(group)
            drawn.extend(group[rng.randrange(m)] for _ in range(m))
        round_means.append(math.fsum(drawn) / total)
    round_means.sort()
    lo = round_means[math.ceil(0.025 * iters) - 1]
    hi = round_means[math.ceil(0.975 * iters) - 1]
    point = math.fsum(delta[i] for i in sorted(ids)) / total
    return point, lo, hi


_ROW_STR = ("checkpoint", "family", "id")
_ROW_BOOL = ("greedy", "formatted", "truncated")


def _validate_rows(rows) -> None:
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in _ROW_STR:
            if not _nonempty_str(row.get(key)):
                raise ValueError(f"{key} phải là str khác rỗng: {row.get(key)!r}")
        for key in _ROW_BOOL:
            if not isinstance(row.get(key), bool):
                raise ValueError(f"{key} phải là bool ở {row['id']}")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError(f"sample_idx sai ở {row['id']}")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError(f"correct phải là int 0 hoặc 1 ở {row['id']}")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError(f"length sai ở {row['id']}")


def _scores(rows: list[dict], pairs: dict, k_list) -> dict:
    """Tính các khóa số trên một tập dòng; pairs: id -> danh sách dòng của id đó."""
    result = {}
    for k in k_list:
        per_id = []
        for task_rows in pairs.values():
            sampled = [r for r in task_rows if not r["greedy"]]
            per_id.append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
        result[f"pass_at_{k}"] = _mean(per_id)
    greedy = [r for r in rows if r["greedy"]]
    result["greedy_accuracy"] = _mean(r["correct"] for r in greedy)
    result["format_rate"] = _mean(float(r["formatted"]) for r in rows)
    result["truncation_rate"] = _mean(float(r["truncated"]) for r in rows)
    result["mean_length"] = _mean(r["length"] for r in rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list phải là dãy int dương")
    k_list = list(k_list)
    if not all(_is_int(k) and k >= 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError(f"k_list phải là dãy int dương không trùng: {k_list!r}")
    _validate_rows(rows)
    if not rows:
        return {}

    # Gom theo (checkpoint, id) và kiểm ràng buộc của từng cặp.
    pairs: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    for (checkpoint, task_id), task_rows in pairs.items():
        if len({r["family"] for r in task_rows}) != 1:
            raise ValueError(f"{checkpoint}/{task_id} có nhiều họ")
        indices = [r["sample_idx"] for r in task_rows]
        if len(set(indices)) != len(indices):
            raise ValueError(f"{checkpoint}/{task_id} trùng sample_idx")
        n_greedy = sum(r["greedy"] for r in task_rows)
        n_sampled = len(task_rows) - n_greedy
        if n_greedy != 1:
            raise ValueError(f"{checkpoint}/{task_id} phải có đúng một greedy")
        if n_sampled < 1:
            raise ValueError(f"{checkpoint}/{task_id} thiếu mẫu thường")
        if any(k > n_sampled for k in k_list):
            raise ValueError(f"k vượt số mẫu thường ({n_sampled}) ở {checkpoint}/{task_id}")

    summary = {}
    for checkpoint in sorted({r["checkpoint"] for r in rows}):
        ck_rows = [r for r in rows if r["checkpoint"] == checkpoint]
        ck_pairs = {tid: rs for (ck, tid), rs in pairs.items() if ck == checkpoint}
        entry = _scores(ck_rows, ck_pairs, k_list)
        by_family = {}
        for family in sorted({r["family"] for r in ck_rows}):
            fam_rows = [r for r in ck_rows if r["family"] == family]
            fam_pairs = {tid: rs for tid, rs in ck_pairs.items() if rs[0]["family"] == family}
            by_family[family] = _scores(fam_rows, fam_pairs, k_list)
        entry["by_family"] = by_family
        summary[checkpoint] = entry
    return summary
