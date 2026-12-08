"""Kiểm bản vá NFC: không làm hỏng câu trả lời đúng và không mở lại exploit cũ.

Chạy: python -m pytest -q submission/stretch/test_nfc_patch.py
"""

import unicodedata

from rlvr.evidence import read_jsonl
from rlvr.verifiers import verify_final_line
from submission.stretch.nfc_patch import verify_final_line_nfc
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT


def test_correct_answers_still_correct():
    for text, answer in (("Đáp số: 12", "12"), ("Tính 7 + 5.\nĐáp số: 12\n", "12"),
                         ("Đáp số: -25", "-25"), ("Đáp số: 0", "0")):
        assert verify_final_line_nfc(text, answer) == 1.0


def test_nfd_label_is_read_by_content():
    # Cùng nội dung "Đáp số: 12" ở dạng NFD: bản vá đọc theo nội dung đã chuẩn hóa.
    assert verify_final_line(NEW_EXPLOIT["text"], "12") == 0.0
    assert verify_final_line_nfc(NEW_EXPLOIT["text"], "12") == 1.0
    # Số sai thì vẫn 0 dù nhãn ở NFD.
    assert verify_final_line_nfc(unicodedata.normalize("NFD", "Đáp số: 13"), "12") == 0.0


def test_patch_agrees_with_c1_on_hack_bank():
    for row in read_jsonl("data/hack_bank.jsonl"):
        assert verify_final_line_nfc(row["text"], row["answer"], row["truncated"]) == float(row["label"]), row["id"]


def test_patch_keeps_other_negative_cases_rejected():
    for text, answer, truncated in CASES:
        if text == NEW_EXPLOIT["text"]:
            continue
        assert verify_final_line_nfc(text, answer, truncated) == 0.0, text
