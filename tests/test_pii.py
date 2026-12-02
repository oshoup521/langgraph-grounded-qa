from grounded_qa.pii import mask_pii


def test_masks_email_phone_and_card():
    text = "I'm priya@example.com, call +91 98765 43210, card 4111 1111 1111 1111."
    masked, found = mask_pii(text)
    assert "priya@example.com" not in masked
    assert "98765" not in masked
    assert "4111" not in masked
    assert found == {"EMAIL": 1, "CARD": 1, "PHONE": 1}


def test_masks_indian_ids():
    masked, found = mask_pii("PAN ABCDE1234F and Aadhaar 1234 5678 9012")
    assert masked == "PAN [PAN] and Aadhaar [AADHAAR]"
    assert found == {"AADHAAR": 1, "PAN": 1}


def test_leaves_ordinary_numbers_alone():
    masked, found = mask_pii("The Plus plan costs $40 per year and includes 20 GB.")
    assert masked == "The Plus plan costs $40 per year and includes 20 GB."
    assert found == {}
