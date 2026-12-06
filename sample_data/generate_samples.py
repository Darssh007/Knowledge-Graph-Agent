"""Creates the DOCX and PDF sample documents (run once: python sample_data/generate_samples.py)."""
from pathlib import Path

import docx
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

HERE = Path(__file__).parent

PROJECT_REPORT = [
    ("Project Report: Insight Lens Platform", None),
    (None, "Insight Lens is a product developed by Orbit Analytics. The Insight Lens project is led by Rahul Verma, who works for Orbit Analytics and knows natural language processing."),
    (None, "The platform uses Python, Streamlit and Neo4j. Insight Lens is used by Riverbend Institute of Technology for student analytics."),
    (None, "Karan Mehta collaborated with Riverbend Institute of Technology on the pilot in August 2023. The pilot ran in Nashik, Maharashtra."),
]

RESEARCH_BRIEF = [
    "Research Brief: Knowledge Graphs in Education",
    "Knowledge graph technology links facts from many documents into one network. Dr. Meera Nair is a professor at Riverbend Institute of Technology and specializes in knowledge graph research.",
    "Riverbend Institute of Technology is located in Nashik, India. The institute partnered with Orbit Analytics in 2023.",
    "Meera Nair teaches machine learning and uses NetworkX and Python in her lab. Her students build dashboards with Streamlit.",
]


def make_docx() -> None:
    document = docx.Document()
    document.add_heading(PROJECT_REPORT[0][0], level=1)
    for _, text in PROJECT_REPORT[1:]:
        document.add_paragraph(text)
    document.save(HERE / "insight_lens_project_report.docx")


def make_pdf() -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(HERE / "knowledge_graph_research_brief.pdf"), pagesize=A4)
    story = [Paragraph(RESEARCH_BRIEF[0], styles["Title"]), Spacer(1, 12)]
    story += [Paragraph(RESEARCH_BRIEF[1], styles["BodyText"]), Spacer(1, 8)]
    story += [Paragraph(RESEARCH_BRIEF[2], styles["BodyText"]), PageBreak()]      # text continues on page 2
    story += [Paragraph(RESEARCH_BRIEF[3], styles["BodyText"])]
    doc.build(story)


if __name__ == "__main__":
    make_docx()
    make_pdf()
    print("Sample DOCX and PDF created in", HERE)
