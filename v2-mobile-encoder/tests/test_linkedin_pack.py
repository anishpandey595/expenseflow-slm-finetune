"""Tests for the 3-Slide White-Theme LinkedIn Launch Pack & Zero-Ban launcher."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src import generate_linkedin_pack as glp

V2_ROOT = Path(__file__).resolve().parent.parent
ASSETS_LINKEDIN_DIR = V2_ROOT / "assets" / "linkedin"
SCRIPT_PATH = V2_ROOT / "scripts" / "open_linkedin_launch.ps1"
GENERATOR_PATH = V2_ROOT / "src" / "generate_linkedin_pack.py"


@pytest.fixture(scope="module")
def generated_pack(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    out_dir = tmp_path_factory.mktemp("linkedin_pack")
    return glp.generate_linkedin_pack(output_dir=out_dir)


def test_load_verified_metrics_matches_disk_jsons() -> None:
    data = glp.load_verified_metrics()
    assert data["eval_count"] == 1000
    assert data["llm_eval_count"] == 100
    assert data["edge"]["int8_mb"] == pytest.approx(32.27, abs=0.05)
    assert data["edge"]["composite"] == pytest.approx(3.591, abs=0.005)
    assert data["llm"]["composite"] == pytest.approx(3.4549, abs=0.005)
    assert data["regex"]["composite"] == pytest.approx(2.3893, abs=0.005)


def test_load_verified_metrics_raises_on_missing_model(tmp_path: Path) -> None:
    bad_kaggle = tmp_path / "kaggle.json"
    bad_kaggle.write_text(json.dumps({"eval_count": 1000, "models": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="minilm-l12"):
        glp.load_verified_metrics(kaggle_path=bad_kaggle)


def test_load_verified_metrics_raises_on_missing_llm(tmp_path: Path) -> None:
    bad_llm = tmp_path / "llm.json"
    bad_llm.write_text(json.dumps({"models": [{"status": "error"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Cloud LLM"):
        glp.load_verified_metrics(llm_path=bad_llm)


@pytest.mark.parametrize("slide_key", ["slide1", "slide2", "slide3"])
def test_generated_pngs_have_valid_magic_headers(
    generated_pack: dict[str, Path], slide_key: str
) -> None:
    png_path = generated_pack[slide_key]
    assert png_path.exists()
    raw = png_path.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(raw) > 20_000


def test_generated_carousel_pdf_is_valid_3_page_pdf(generated_pack: dict[str, Path]) -> None:
    pdf_path = generated_pack["pdf"]
    assert pdf_path.exists()
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-")
    # Matplotlib PdfPages writes /Type /Page for each page (excluding /Type /Pages)
    page_objs = re.findall(rb"/Type\s*/Page\b(?!s)", raw)
    assert len(page_objs) == 3


def test_cli_main_generates_all_artifacts_in_tmp_dir(tmp_path: Path) -> None:
    rc = glp.main(["--output-dir", str(tmp_path)])
    assert rc == 0
    expected = {
        "slide1_speed_cost_privacy.png",
        "slide2_accuracy_head_to_head.png",
        "slide3_english_hinglish_india.png",
        "IndicFin_Edge_LinkedIn_Carousel.pdf",
        "linkedin_post.txt",
        "first_comment.txt",
    }
    assert expected.issubset({p.name for p in tmp_path.iterdir()})


def test_white_theme_palette_enforced_and_no_dark_navy() -> None:
    assert glp.BG_WHITE == "#FFFFFF"
    assert glp.AXES_BG == "#F8FAFC"
    assert glp.INK_DARK == "#0F172A"
    assert glp.GRID_COLOR == "#E2E8F0"
    assert glp.TEAL_EDGE == "#0D9488"
    assert glp.VIOLET_LLM == "#7C3AED"
    assert glp.AMBER_REGEX == "#D97706"
    assert glp.BLUE_ENGLISH == "#2563EB"
    source = GENERATOR_PATH.read_text(encoding="utf-8")
    assert "#0B1120" not in source.upper()


def test_disk_assets_exist_and_are_valid() -> None:
    for name in (
        "slide1_speed_cost_privacy.png",
        "slide2_accuracy_head_to_head.png",
        "slide3_english_hinglish_india.png",
    ):
        raw = (ASSETS_LINKEDIN_DIR / name).read_bytes()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    pdf_raw = (ASSETS_LINKEDIN_DIR / "IndicFin_Edge_LinkedIn_Carousel.pdf").read_bytes()
    assert pdf_raw.startswith(b"%PDF-")
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf_raw)) == 3


def test_linkedin_post_has_zero_internal_ablation_drama(generated_pack: dict[str, Path]) -> None:
    post = generated_pack["post"].read_text(encoding="utf-8")
    lowered = post.lower()
    for forbidden in ("v2.0", "v2.1", "ablation", "minilm-l6"):
        assert forbidden not in lowered


def test_generator_has_zero_internal_ablation_drama() -> None:
    source = GENERATOR_PATH.read_text(encoding="utf-8").lower()
    for forbidden in ("v2.0", "v2.1", "ablation", "minilm-l6"):
        assert forbidden not in source


def test_linkedin_post_contains_verified_external_metrics(generated_pack: dict[str, Path]) -> None:
    post = generated_pack["post"].read_text(encoding="utf-8")
    for token in (
        "32.3",
        "3.59",
        "3.45",
        "2.39",
        "33.9x",
        "113.8x",
        "n=100",
        "n=1,000",
        "4% JSON fail rate",
        "15.2%",
        "₹3,825",
    ):
        assert token in post


def test_first_comment_contains_all_three_live_urls(generated_pack: dict[str, Path]) -> None:
    comment = generated_pack["comment"].read_text(encoding="utf-8")
    assert "https://huggingface.co/spaces/anish595/indic-fin-edge-v2-demo" in comment
    assert "https://huggingface.co/anish595/indic-fin-edge-v2-onnx" in comment
    assert (
        "https://github.com/anishpandey595/expenseflow-slm-finetune/tree/main/v2-mobile-encoder"
        in comment
    )


def test_zero_pii_secret_or_leak_across_pack(generated_pack: dict[str, Path]) -> None:
    files_to_scan = [
        GENERATOR_PATH,
        SCRIPT_PATH,
        generated_pack["post"],
        generated_pack["comment"],
        ASSETS_LINKEDIN_DIR / "linkedin_post.txt",
        ASSETS_LINKEDIN_DIR / "first_comment.txt",
    ]
    secret_regexes = (
        r"hf_[A-Za-z0-9]{20,}",
        r"nvapi-[A-Za-z0-9_-]{20,}",
        r"gsk_[A-Za-z0-9]{20,}",
        r"AIza[0-9A-Za-z_-]{20,}",
    )
    for path in files_to_scan:
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {path}"
        text = raw.decode("utf-8")
        forbidden_brand = bytes.fromhex("756e6d757465").decode("ascii")
        assert forbidden_brand not in text.lower(), f"Forbidden brand string found in {path}"
        for pat in secret_regexes:
            assert not re.search(pat, text), f"Secret pattern {pat!r} found in {path}"


def test_open_linkedin_launch_script_is_zero_ban_and_safe() -> None:
    assert SCRIPT_PATH.exists()
    text = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "Set-Clipboard" in text
    assert "explorer.exe" in text
    assert "https://www.linkedin.com/feed/?shareActive=true" in text
    assert "IndicFin_Edge_LinkedIn_Carousel.pdf" in text
    assert "first_comment.txt" in text
    lowered = text.lower()
    for banned in (
        "playwright",
        "selenium",
        "puppeteer",
        "li_at",
        "password",
        "invoke-webrequest",
        "invoke-restmethod",
    ):
        assert banned not in lowered
