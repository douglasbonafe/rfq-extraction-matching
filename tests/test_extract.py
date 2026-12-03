from rfqmatch.extract import detect_customer, parse_line_items, read_document

EMAIL = """From: Dana Keller <dana.keller@hollisterfab.com>
Subject: RFQ HOL-2601

Hi team,
Please quote the following:
- 250 pcs  HB-0616-24-S6 3/8-16 x 1-1/2 hex bolt 316SS
2. 1/2" brass 90 elbow (DFS-EL90-08-BR) - qty 40
We need 12 each of 1in brass ball valve threaded. Delivery required within 2 weeks of PO.
Phone: 555-0142 ext 31

Thanks,
Dana
"""


def test_list_and_prose_lines_with_quantities():
    items = parse_line_items(EMAIL)
    assert [(i.qty, i.uom) for i in items] == [(250, "EA"), (40, "EA"), (12, "EA")]
    assert items[0].raw_text == "HB-0616-24-S6 3/8-16 x 1-1/2 hex bolt 316SS"
    assert items[0].pn_tokens == ["HB-0616-24-S6"]
    assert items[1].raw_text == '1/2" brass 90 elbow (DFS-EL90-08-BR)'
    assert items[2].raw_text == "1in brass ball valve threaded"


def test_pipe_table():
    text = "Line | Qty | UOM | Part # | Description\n1 | 4 | EA |  | 2 in 316SS hex nipple NPT\n" \
           "2 | 50 | EA | HOL-49709 | 3/8-16 x 3/4 HHCS zinc\n\nThanks\n"
    items = parse_line_items(text)
    assert [(i.qty, i.raw_text, i.pn_tokens) for i in items] == [
        (4, "2 in 316SS hex nipple NPT", []), (50, "HOL-49709 3/8-16 x 3/4 HHCS zinc", ["HOL-49709"])]


def test_pdf_table_text_layer(tmp_path):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Courier", size=8)
    for row in (["Line", "Qty", "UOM", "Item / Part No.", "Description"],
                ["1", "10", "EA", "ACM HN-0616-ZP", "3/8-16 hex nut zinc plated"],
                ["2", "4", "EA", "", "1.5in carbon steel hex nipple"]):
        for w, v in zip([12, 14, 14, 46, 110], row):
            pdf.cell(w, 5, v)
        pdf.ln(5)
    path = tmp_path / "rfq.pdf"
    pdf.output(str(path))
    items = parse_line_items(read_document(path))
    assert [(i.qty, i.raw_text) for i in items] == [
        (10, "ACM HN-0616-ZP 3/8-16 hex nut zinc plated"), (4, "1.5in carbon steel hex nipple")]


def test_customer_detected_from_sender_domain():
    customers = [{"code": "HOL", "name": "Hollister Fabrication", "domain": "hollisterfab.com"}]
    assert detect_customer(EMAIL, customers) == "HOL"
