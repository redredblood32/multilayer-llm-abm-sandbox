"""Exercise Streamlit's page code without model calls or a browser."""
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest


def offline(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple):
        raise RuntimeError("Setup checks must not contact a provider")


sys.addaudithook(offline)
page = AppTest.from_file(str(Path(sys.argv[1]).resolve()), default_timeout=180).run()
if page.exception:
    raise RuntimeError("; ".join(str(item.value) for item in page.exception))
if not (page.button or page.markdown or page.title or page.selectbox or page.info):
    raise RuntimeError("The application did not display a start page.")
print("Page OK", sys.argv[1])
