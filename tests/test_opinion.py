"""Luật Opinion Mining bản 2 (mục 4.3). Mỗi test ứng với một lỗi đã thấy khi soi tay hoặc một luật đã chốt."""
import pytest

from aspectrec.opinion import analyze, extract


def by_aspect(text):
    return {o["aspect"]: o for o in extract(text)}


def test_output_format_and_clause_split():
    r = by_aspect("The battery easily lasts two days, but the camera is not great in low light.")
    assert r["battery"]["polarity"] == "positive"
    assert r["camera"]["polarity"] == "negative"  # "but" tách mệnh đề, "not" đảo "great"
    assert "camera" in r["camera"]["evidence"] and "battery" not in r["camera"]["evidence"]


def test_no_aspect_means_empty_not_neutral():
    assert extract("Love it, five stars!") == []


def test_mentioned_without_opinion_is_neutral():
    assert by_aspect("It has a camera.")["camera"]["polarity"] == "neutral"


def test_shipping_clause_is_skipped():
    res = analyze("Fast shipping. Arrived early.")
    assert res.opinions == []
    assert all(c.skipped for c in res.clauses)


def test_fast_next_to_charging_goes_to_battery_not_performance():
    r = by_aspect("Fast charging works")
    assert set(r) == {"battery"} and r["battery"]["polarity"] == "positive"


def test_self_polar_keyword_with_negation():
    r = by_aspect("It doesn't feel or look cheap")
    assert r["durability"]["polarity"] == "positive"  # "cheap" tự mang cảm xúc âm, bị "doesn't" đảo
    assert by_aspect("So cheap, I bought two")["price"]["polarity"] == "negative"  # cheap đứng riêng vẫn là Giá
    assert by_aspect("Very durable")["durability"]["polarity"] == "positive"


def test_negation_window_of_four_words():
    assert by_aspect("It didn't have a halfway decent design")["design"]["polarity"] == "negative"


def test_case_and_bare_power_are_not_aspects():
    assert extract("Nice case") == []
    assert "battery" not in by_aspect("My moto g power is great")


def test_power_bank_phrase_and_plural_lemma():
    assert by_aspect("This power bank is great")["battery"]["polarity"] == "positive"
    assert by_aspect("The cables are terrible")["fit"]["polarity"] == "negative"


def test_context_rule_long():
    assert by_aspect("Battery life is long")["battery"]["polarity"] == "positive"
    assert by_aspect("Charging takes long")["battery"]["polarity"] == "negative"


@pytest.mark.xfail(reason="Lỗi đã biết (mục 4.3): kỳ vọng không đạt chưa có luật", strict=True)
def test_unmet_expectation():
    assert by_aspect("Expected faster charging")["battery"]["polarity"] == "negative"


def test_html_is_cleaned_and_br_splits_clauses():
    res = analyze("Great battery.<br /><br />The screen &#34;cracked&#34;")
    assert [c.text for c in res.clauses] == ["Great battery", 'The screen "cracked"']
    assert {o.aspect: o.polarity for o in res.opinions}["display"] == "negative"


# ---- luật v2.1 ----
def test_product_phrases_are_not_aspects():
    assert extract("Good screen protector") == []
    assert extract("These screen protectors are great") == []
    assert "display" in by_aspect("The screen protector made my screen dim")  # "screen" thứ hai vẫn là khía cạnh


def test_cheap_about_quality_goes_to_durability():
    r = by_aspect("Looks cheap")
    assert "price" not in r and r["durability"]["polarity"] == "negative"
    assert by_aspect("Cheap plastic")["durability"]["polarity"] == "negative"


def test_fit_as_verb_is_self_polar_but_not_as_noun():
    assert by_aspect("Don't fit")["fit"]["polarity"] == "negative"
    assert by_aspect("Fit both Z Flip 3 and Flip 4")["fit"]["polarity"] == "positive"
    assert by_aspect("The fit is loose")["fit"]["polarity"] == "negative"  # danh từ: không cộng thêm +1


def test_like_as_preposition_or_like_to_is_not_praise():
    assert by_aspect("I often like to charge both")["battery"]["polarity"] == "neutral"
    assert by_aspect("The watch looks more like orange")["design"]["polarity"] == "neutral"
    assert by_aspect("I like the feel")["design"]["polarity"] == "positive"


def test_easy_after_damage_word_is_negative():
    assert by_aspect("It broke easy after I dropped it")["durability"]["polarity"] == "negative"
    assert by_aspect("The screen scratches easily")["display"]["polarity"] == "negative"
    assert by_aspect("Charges very quickly")["battery"]["polarity"] == "positive"


# ---- khía cạnh mới v2.2 ----
def test_new_aspects():
    assert by_aspect("Super easy to install, no bubbles")["install"]["polarity"] == "positive"
    assert by_aspect("Bubbles everywhere")["install"]["polarity"] == "negative"
    assert by_aspect("It doesn't protect the camera")["protection"]["polarity"] == "negative"
    assert by_aspect("Dropped it twice, survived")["protection"]["polarity"] == "positive"
    assert by_aspect("The magnet is strong")["grip"]["polarity"] == "positive"
    assert by_aspect("It doesn't hold my phone")["grip"]["polarity"] == "negative"
    assert extract("Great car mount") == []  # "mount" là tên sản phẩm, không phải khía cạnh


def test_v23_infinitive_verb_has_no_self_polarity():
    # "to fit" là động từ nguyên mẫu, không triệt tiêu "Does not fit"
    r = by_aspect("Does not fit.\nYou must cut the hole so it will allow the oval lens to fit.")
    assert r["fit"]["polarity"] == "negative"
    assert "fit" not in by_aspect("I wanted something to hold my phone in the car")


def test_v23_package_is_not_shipping():
    r = by_aspect("I opened the package to read the instructions and they were bad")
    assert r["install"]["polarity"] == "negative"
    assert by_aspect("The package arrived late, battery is fine") == {}  # vẫn lọc mệnh đề giao hàng


def test_v23_high_low_quality_and_price():
    assert by_aspect("High quality")["durability"]["polarity"] == "positive"
    assert by_aspect("Low quality")["durability"]["polarity"] == "negative"
    r = by_aspect("Low priced but high quality")
    assert r["price"]["polarity"] == "positive" and r["durability"]["polarity"] == "positive"
    assert by_aspect("The price is too high")["price"]["polarity"] == "negative"
    assert by_aspect("high quality at a low price")["price"]["polarity"] == "positive"


def test_v23_case_parts_and_listing_photos_are_not_camera():
    assert "camera" not in by_aspect("The wider area around the camera visor bothered me")
    assert "camera" not in by_aspect("You must cut the camera holes yourself")
    assert "camera" not in by_aspect("Pretty color, true to the picture")
    assert "camera" not in by_aspect("See attached photos")
    assert by_aspect("The camera takes great photos")["camera"]["polarity"] == "positive"
