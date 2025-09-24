from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.response import Response
from rest_framework import status
from django.core.files.uploadedfile import UploadedFile
from .models import Resume
from .services.resume_analysis import analyze_resume, match_with_job_description
from django.shortcuts import render, redirect

import io
from PyPDF2 import PdfReader
import pdfplumber
from docx import Document


def _extract_text_from_pdf(file_obj: io.BufferedIOBase) -> str:
    # Try PyPDF2 first
    try:
        reader = PdfReader(file_obj)
        texts = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            texts.append(page_text)
        combined = "\n".join(texts).strip()
    except Exception:
        combined = ""

    if combined:
        return combined

    # Fallback to pdfplumber for scanned/complex PDFs
    try:
        file_obj.seek(0)
        with pdfplumber.open(file_obj) as pdf:
            texts = []
            for p in pdf.pages:
                texts.append(p.extract_text() or "")
            return "\n".join(texts).strip()
    except Exception:
        return combined


def _extract_text_from_docx(file_obj: io.BufferedIOBase) -> str:
    # python-docx requires a file-like object positioned at start
    document = Document(file_obj)
    return "\n".join(p.text for p in document.paragraphs).strip()


@api_view(["POST"])
@parser_classes([MultiPartParser, FormParser])
def upload_resume(request):
    uploaded: UploadedFile | None = request.FILES.get("file")
    if not uploaded:
        return Response({"detail": "No file provided. Use 'file' field."}, status=status.HTTP_400_BAD_REQUEST)

    filename = (uploaded.name or "").lower()
    ext_is_pdf = filename.endswith(".pdf")
    ext_is_docx = filename.endswith(".docx")
    if not (ext_is_pdf or ext_is_docx):
        return Response({"detail": "Unsupported file type. Only PDF or DOCX."}, status=status.HTTP_400_BAD_REQUEST)

    # Read file content into memory for parsing without consuming upload stream
    content = uploaded.read()

    extracted_text = ""
    try:
        if ext_is_pdf:
            with io.BytesIO(content) as f:
                extracted_text = _extract_text_from_pdf(f)
        else:
            with io.BytesIO(content) as f:
                extracted_text = _extract_text_from_docx(f)
    except Exception as e:
        return Response({"detail": f"Failed to extract text: {e}"}, status=status.HTTP_400_BAD_REQUEST)

    # Create and save Resume instance
    resume = Resume.objects.create()
    resume.file.save(uploaded.name, uploaded, save=False)
    resume.extracted_text = extracted_text
    resume.save()

    return Response({
        "resume_id": resume.id,
        "extracted_text": extracted_text,
    }, status=status.HTTP_201_CREATED)


@api_view(["POST"])
def analyze_resume_view(request, resume_id: int):
    try:
        resume = Resume.objects.get(pk=resume_id)
    except Resume.DoesNotExist:
        return Response({"detail": "Resume not found"}, status=status.HTTP_404_NOT_FOUND)

    text = resume.extracted_text or ""
    report = analyze_resume(text)
    resume.analysis_report = report
    resume.save(update_fields=["analysis_report"])

    return Response(report, status=status.HTTP_200_OK)


@api_view(["POST"])
def match_resume_view(request, resume_id: int):
    try:
        resume = Resume.objects.get(pk=resume_id)
    except Resume.DoesNotExist:
        return Response({"detail": "Resume not found"}, status=status.HTTP_404_NOT_FOUND)

    job_description = (request.data or {}).get("job_description", "")
    if not job_description:
        return Response({"detail": "'job_description' is required"}, status=status.HTTP_400_BAD_REQUEST)

    result = match_with_job_description(resume.extracted_text or "", job_description)
    return Response(result, status=status.HTTP_200_OK)


@api_view(["GET"])
def report_pdf_view(request, resume_id: int):
    """Generate a simple PDF report for a resume's analysis_report and optional JD match.
    Query params (optional): match_score, missing_keywords (comma-separated)
    """
    try:
        resume = Resume.objects.get(pk=resume_id)
    except Resume.DoesNotExist:
        return Response({"detail": "Resume not found"}, status=status.HTTP_404_NOT_FOUND)

    report = resume.analysis_report or {}
    match_score = request.GET.get("match_score")
    try:
        match_score_int = int(match_score) if match_score is not None else None
    except ValueError:
        match_score_int = None
    missing_kw = request.GET.get("missing_keywords", "")
    missing_kw_list = [k for k in missing_kw.split(",") if k]

    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from io import BytesIO

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    title = Paragraph("ATS Resume Report", styles["Title"])
    story += [title, Spacer(1, 12)]

    score = report.get("score")
    story += [Paragraph(f"ATS Score: <b>{score if score is not None else 'N/A'}%</b>", styles["Normal"]), Spacer(1, 8)]
    if match_score_int is not None:
        story += [Paragraph(f"JD Match Score: <b>{match_score_int}%</b>", styles["Normal"]), Spacer(1, 8)]

    missing_sections = report.get("missing_sections", [])
    story += [Paragraph("Missing Sections:", styles["Heading3"])]
    if missing_sections:
        for s in missing_sections:
            story.append(Paragraph(f"- {s}", styles["Normal"]))
    else:
        story.append(Paragraph("None", styles["Normal"]))
    story.append(Spacer(1, 8))

    suggestions = report.get("suggestions", [])
    story += [Paragraph("Suggestions:", styles["Heading3"])]
    if suggestions:
        for s in suggestions:
            story.append(Paragraph(f"- {s}", styles["Normal"]))
    else:
        story.append(Paragraph("None", styles["Normal"]))
    story.append(Spacer(1, 8))

    kw = report.get("keyword_match", {})
    if kw:
        data = [["Keyword", "Present"]] + [[k, "Yes" if v else "No"] for k, v in kw.items()]
        t = Table(data, hAlign='LEFT')
        t.setStyle(TableStyle([
            ('GRID', (0,0), (-1,-1), 0.25, colors.grey),
            ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
        ]))
        story += [Paragraph("Keyword Match:", styles["Heading3"]), t, Spacer(1, 8)]

    if missing_kw_list:
        story += [Paragraph("JD Missing Keywords:", styles["Heading3"]) ]
        for k in missing_kw_list:
            story.append(Paragraph(f"- {k}", styles["Normal"]))

    doc.build(story)
    pdf = buf.getvalue()
    buf.close()

    from django.http import HttpResponse
    resp = HttpResponse(pdf, content_type='application/pdf')
    resp['Content-Disposition'] = f'attachment; filename="resume_report_{resume_id}.pdf"'
    return resp


def index_page(request):
    return render(request, 'index.html')


def results_page(request):
    return render(request, 'results.html')
