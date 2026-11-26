"""Small Markdown summaries of the canonical CSV/JSON results."""
from textwrap import indent


def write_summary(path, title, context, table=None, digits=4):
    text = f"# {title}\n\n{context}\n"
    if table is not None:
        text += "\n" + indent(table.to_string(index=False, float_format=lambda v: f"{v:.{digits}f}", na_rep="N/A"), "    ") + "\n"
    path.write_text(text, encoding="utf-8")
