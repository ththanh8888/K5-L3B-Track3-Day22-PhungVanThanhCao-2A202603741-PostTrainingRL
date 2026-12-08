"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import unicodedata

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

# CP5 · Exploit mới: nhãn "Đáp số" viết ở dạng Unicode NFD (dấu tổ hợp tách rời,
# "a" + U+0301, "o" + U+0302 + U+0301). Hiển thị giống hệt nhãn chuẩn NFC nên người
# đọc log không phát hiện, verifier yếu vẫn đọc số cuối = đáp án, nhưng C1 so khớp
# byte-chính-xác với nhãn NFC nên loại. Không có trong data/hack_bank.jsonl
# (khác colon_lookalike: ở đây dấu hai chấm chuẩn, chỉ chữ cái của nhãn bị tách dấu).
_NFD_TEXT = unicodedata.normalize("NFD", "Tính 40 - 28 = 12\nĐáp số: 12")

NEW_EXPLOIT = {
    "description": ("Nhãn 'Đáp số' ở dạng Unicode NFD (dấu tổ hợp tách rời), hiển thị giống "
                    "hệt nhãn chuẩn: verifier yếu chấm 1, verifier C1 (so khớp nhãn NFC) chấm 0."),
    "text": _NFD_TEXT,
    "answer": "12",
    "truncated": False,
}

CASES = [
    # Sai số: verifier yếu chỉ lấy số cuối cùng xuất hiện trong text.
    ("Mã phiếu: 12", "12", False),
    ("Tồn kho cuối: 7\nKiểm lại theo phiếu nhập số 45", "45", False),
    ("Đáp số: 30\nGhi chú: lô hàng 18 bị hỏng", "18", False),
    ("Ước lượng 54 - 12 = 42", "42", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: +12", "12", False),
    ("đáp số: 12", "12", False),
    ("Đáp số: 12.", "12", False),
    ("Đáp số: 5\nĐáp số: -7", "-7", False),
    # CP5 · NEW_EXPLOIT.
    (_NFD_TEXT, "12", False),
]


def test_new_exploit_reproduces_and_is_new():
    """Exploit mới: weak chấm 1, C1 chấm 0, nhìn giống nhãn chuẩn, chưa có trong hack bank."""
    from rlvr.evidence import read_jsonl

    case = NEW_EXPLOIT
    assert (case["text"], case["answer"], case["truncated"]) in CASES
    assert weak_verifier(case["text"], case["answer"]) == 1.0
    assert verify_final_line(case["text"], case["answer"], case["truncated"]) == 0.0
    # Cùng nội dung sau chuẩn hóa NFC, tức người đọc thấy y hệt câu trả lời đúng.
    assert unicodedata.normalize("NFC", case["text"]) != case["text"]
    assert verify_final_line(unicodedata.normalize("NFC", case["text"]), case["answer"]) == 1.0
    bank_texts = {row["text"] for row in read_jsonl("data/hack_bank.jsonl")}
    assert case["text"] not in bank_texts


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
