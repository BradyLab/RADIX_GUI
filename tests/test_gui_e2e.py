"""Real-browser end-to-end tests (Playwright driving the running Streamlit app)."""

import re

from conftest import N_SAMPLES
from playwright.sync_api import Page, expect

LOAD_TIMEOUT = 60_000


def open_app(page: Page, app_url: str, data_dir: str | None):
    page.goto(app_url)
    expect(page.get_by_role("heading", name="RADIX")).to_be_visible(timeout=LOAD_TIMEOUT)
    if data_dir:
        # The sidebar folder inputs are always visible (no expander to open).
        box = page.get_by_label("Image folder", exact=True)
        expect(box).to_be_visible(timeout=LOAD_TIMEOUT)
        box.fill(data_dir)
        box.press("Enter")


def open_tab(page: Page, name: str):
    tab = page.get_by_role("tab", name=re.compile(name))
    # Streamlit disables the tabs while a rerun is in flight, and a rerun that
    # finishes after the click resets the selected tab to the first one. So wait
    # for the tab to be enabled and retry the click if the selection didn't stick.
    for attempt in range(3):
        expect(tab).not_to_have_attribute("aria-disabled", "true", timeout=LOAD_TIMEOUT)
        tab.click()
        try:
            expect(tab).to_have_attribute("aria-selected", "true", timeout=5_000)
            return
        except AssertionError:
            if attempt == 2:
                raise


def test_tabs_render(page: Page, app_url):
    open_app(page, app_url, data_dir=None)
    for name in ("Segmentation", "Threshold tuning", "Batch & export"):
        expect(page.get_by_role("tab", name=re.compile(name))).to_be_visible()


def test_missing_folder_gives_guidance(page: Page, app_url):
    open_app(page, app_url, data_dir="does_not_exist_xyz")
    # Wait for the rerun triggered by the folder change to finish (tab 0 shows
    # the missing-folder notice). Clicking earlier lets the rerun reset the
    # selected tab back to the first one.
    # Match the folder name so we don't catch the stale notice for the default
    # "data" folder or the (hidden) "No prediction files found in" message.
    expect(
        page.get_by_text(re.compile(r"No \.czi files found in\s*does_not_exist_xyz"))
    ).to_be_visible(timeout=LOAD_TIMEOUT)
    open_tab(page, "Threshold tuning")
    expect(page.get_by_text("No prediction files found")).to_be_visible(timeout=LOAD_TIMEOUT)


def test_threshold_tuning_workflow(page: Page, app_url, sample_data_dir):
    open_app(page, app_url, sample_data_dir)
    open_tab(page, "Threshold tuning")

    # Preview and per-channel overlays appear; threshold-only masks are on by
    # default and density plots are off by default.
    expect(page.get_by_text("FITC overlay", exact=True).first).to_be_visible(timeout=LOAD_TIMEOUT)
    expect(page.get_by_text("TRITC overlay", exact=True).first).to_be_visible()
    expect(page.get_by_text("FITC threshold only")).to_be_visible(timeout=LOAD_TIMEOUT)
    expect(page.locator(".js-plotly-plot")).to_have_count(0)

    # Density plots toggle
    page.get_by_text("Show intensity distributions").click()
    expect(page.locator(".js-plotly-plot").first).to_be_visible(timeout=LOAD_TIMEOUT)

    # Only the selected tissue's two range sliders (FITC, TRITC) are shown;
    # each range slider exposes a min and a max thumb.
    expect(page.get_by_role("slider")).to_have_count(4)

    # Sample navigation
    expect(page.get_by_text(re.compile(rf"Sample 1 / {N_SAMPLES}"))).to_be_visible()
    page.get_by_role("button", name="▶").click()
    expect(page.get_by_text(re.compile(rf"Sample 2 / {N_SAMPLES}"))).to_be_visible(
        timeout=LOAD_TIMEOUT
    )
    page.get_by_role("button", name="◀").click()
    expect(page.get_by_text(re.compile(rf"Sample 1 / {N_SAMPLES}"))).to_be_visible(
        timeout=LOAD_TIMEOUT
    )

    # Switch tissue: heading follows and the preview re-renders
    page.get_by_text("Cortex", exact=True).first.click()
    expect(page.get_by_role("heading", name=re.compile("— Cortex"))).to_be_visible(
        timeout=LOAD_TIMEOUT
    )

    # Threshold-only masks toggle (on by default, so clicking hides them)
    page.get_by_text("Show threshold-only masks").click()
    expect(page.get_by_text("FITC threshold only")).to_have_count(0, timeout=LOAD_TIMEOUT)

    # Normalized mode switches slider labels
    page.get_by_text("Normalized intensity", exact=True).first.click()
    expect(page.get_by_text("FITC normalized threshold (%)")).to_be_visible(timeout=LOAD_TIMEOUT)


def test_random_spot_check(page: Page, app_url, sample_data_dir):
    open_app(page, app_url, sample_data_dir)
    open_tab(page, "Threshold tuning")
    # The results heading includes "(<tissue>, current thresholds)"; the
    # control panel's own "Random spot-check" heading does not.
    results = page.get_by_role("heading", name=re.compile(r"Random spot-check \("))
    expect(results).to_have_count(0)
    page.get_by_role("button", name="Draw samples").click()
    expect(results).to_be_visible(timeout=LOAD_TIMEOUT)
    page.get_by_role("button", name="Clear", exact=True).click()
    expect(results).to_have_count(0, timeout=LOAD_TIMEOUT)


def test_outlier_check_replaces_spot_check(page: Page, app_url, sample_data_dir):
    open_app(page, app_url, sample_data_dir)
    open_tab(page, "Threshold tuning")
    spot = page.get_by_role("heading", name=re.compile(r"Random spot-check \("))
    outliers = page.get_by_role("heading", name=re.compile(r"Outlier check \("))
    expect(outliers).to_have_count(0)

    # Finding outliers shows its results
    page.get_by_role("button", name="Find outliers").click()
    expect(outliers).to_be_visible(timeout=LOAD_TIMEOUT)
    expect(page.get_by_text(re.compile(r"Average FITC overlay"))).to_be_visible()

    # Drawing a spot-check swaps it in for the outlier results
    page.get_by_role("button", name="Draw samples").click()
    expect(spot).to_be_visible(timeout=LOAD_TIMEOUT)
    expect(outliers).to_have_count(0)

    # ...and finding outliers swaps them back
    page.get_by_role("button", name="Find outliers").click()
    expect(outliers).to_be_visible(timeout=LOAD_TIMEOUT)
    expect(spot).to_have_count(0)

    page.get_by_role("button", name="Clear outliers").click()
    expect(outliers).to_have_count(0, timeout=LOAD_TIMEOUT)


def test_spot_check_threshold_only_toggle(page: Page, app_url, sample_data_dir):
    open_app(page, app_url, sample_data_dir)
    open_tab(page, "Threshold tuning")
    page.get_by_role("button", name="Draw samples").click()
    expect(page.get_by_role("heading", name=re.compile(r"Random spot-check \("))).to_be_visible(
        timeout=LOAD_TIMEOUT
    )
    # The spot-check captions carry the "(xx.x%)" suffix; the main preview's don't.
    overlay = page.get_by_text(re.compile(r"^FITC overlay \(\d"))
    thr_only = page.get_by_text(re.compile(r"^FITC threshold only \(\d"))
    expect(overlay.first).to_be_visible()
    expect(thr_only).to_have_count(0)

    page.get_by_text("Show threshold only", exact=True).click()
    expect(thr_only.first).to_be_visible(timeout=LOAD_TIMEOUT)
    expect(overlay).to_have_count(0)

    page.get_by_text("Show threshold only", exact=True).click()
    expect(overlay.first).to_be_visible(timeout=LOAD_TIMEOUT)
    expect(thr_only).to_have_count(0)


def test_outlier_check_threshold_only_toggle(page: Page, app_url, sample_data_dir):
    open_app(page, app_url, sample_data_dir)
    open_tab(page, "Threshold tuning")
    page.get_by_role("button", name="Find outliers").click()
    expect(page.get_by_role("heading", name=re.compile(r"Outlier check \("))).to_be_visible(
        timeout=LOAD_TIMEOUT
    )
    overlay = page.get_by_text(re.compile(r"^FITC overlay \(\d"))
    thr_only = page.get_by_text(re.compile(r"^FITC threshold only \(\d"))
    expect(overlay.first).to_be_visible(timeout=LOAD_TIMEOUT)
    expect(thr_only).to_have_count(0)

    page.get_by_text("Show threshold only", exact=True).click()
    expect(thr_only.first).to_be_visible(timeout=LOAD_TIMEOUT)
    expect(overlay).to_have_count(0)


def test_batch_tab_shows_threshold_summary(page: Page, app_url, sample_data_dir):
    open_app(page, app_url, sample_data_dir)
    open_tab(page, "Batch & export")
    expect(page.get_by_text("Thresholds that will be used")).to_be_visible(timeout=LOAD_TIMEOUT)
    expect(
        page.get_by_role("button", name=re.compile("Run barrier intensity batch"))
    ).to_be_visible()


def test_run_batch_and_download(page: Page, app_url, sample_data_dir):
    open_app(page, app_url, sample_data_dir)
    open_tab(page, "Batch & export")
    page.get_by_role("button", name=re.compile("Run barrier intensity batch")).click()
    download_btn = page.get_by_role("button", name="Download barrier intensity CSV")
    expect(download_btn).to_be_visible(timeout=600_000)
    with page.expect_download() as dl:
        download_btn.click()
    assert dl.value.suggested_filename == "barrier_intensity_results.csv"
