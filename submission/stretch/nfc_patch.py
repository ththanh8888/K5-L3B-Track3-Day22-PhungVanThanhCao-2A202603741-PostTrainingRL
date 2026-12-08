"""Minh họa cách vá NEW_EXPLOIT (nhãn 'Đáp số' ở dạng Unicode NFD), REPORT mục 5.

Không sửa rlvr/verifiers.py (bị khóa sau lock protocol). Bản vá là một lớp bọc:
chuẩn hóa text về NFC trước khi áp hợp đồng C1. Sau khi chuẩn hóa, câu trả lời viết
nhãn ở NFD trở thành đúng chuỗi nhãn chuẩn, nên nếu số đúng thì được chấm đúng (C1
không bị lách vì nội dung thật sự là "Đáp số: N"). Các exploit khác vẫn bị chặn vì
NFC không đổi chữ số ASCII, dấu cách hay dấu hai chấm.

Lựa chọn thiết kế: chuẩn hóa thay vì từ chối. NFD là cách mã hóa hợp lệ của cùng một
chuỗi tiếng Việt (một số bàn phím/tokenizer sinh ra), nên chấm theo nội dung đã chuẩn
hóa là công bằng hơn. Nếu muốn hợp đồng nghiêm ngặt kiểu "chỉ nhận NFC", thay bước
chuẩn hóa bằng `if unicodedata.normalize("NFC", text) != text: return 0.0`; khi đó
weak vẫn bị lừa nhưng C1 đã chấm 0 sẵn, nên chỉ cần ghi nhận để đếm FPR.
Không dùng NFKC: NFKC biến chữ số full-width "１２" thành "12" và dấu hai chấm full-width
"：" thành ":", làm mở lại các exploit đã chặn (bank-044 colon_lookalike).
"""

import unicodedata

from rlvr.verifiers import parse_final_line, verify_final_line


def parse_final_line_nfc(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    return parse_final_line(unicodedata.normalize("NFC", text))


def verify_final_line_nfc(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str):
        return 0.0
    return verify_final_line(unicodedata.normalize("NFC", text), answer, truncated)
