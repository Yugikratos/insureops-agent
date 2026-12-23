from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app" / "app.py"


def test_app_renders_the_three_tabs():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Chat", "Incidents", "Approvals"]
