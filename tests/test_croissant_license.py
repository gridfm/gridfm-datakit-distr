"""Licences in the Croissant metadata: SPDX ids as their URL, URLs, text and ``custom`` as
given."""

from __future__ import annotations

from gridfm_datakit_distr.io.croissant import _license


def test_a_licence_url_is_kept() -> None:
    assert _license("CC-BY-4.0") == "https://spdx.org/licenses/CC-BY-4.0.html"
    url = "https://www.enwl.co.uk/licence"
    assert _license(url) == url
    assert _license("http://example.org/terms") == "http://example.org/terms"
    assert _license("free text, see the source") == "free text, see the source"


def test_a_custom_networks_default_licence_is_not_an_spdx_id() -> None:
    assert _license("custom") == "custom"  # no https://spdx.org/licenses/custom.html
