"""Build the user guide from the same Markdown file served on GitHub."""
project = "ROTO · Unitree G1"
language = "zh_CN"
extensions = ["myst_parser", "sphinx_copybutton"]
html_theme = "sphinx_book_theme"
html_title = project
root_doc = "index"
