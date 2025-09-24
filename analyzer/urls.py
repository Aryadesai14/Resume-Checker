from django.urls import path
from .views import upload_resume, analyze_resume_view, match_resume_view, index_page, results_page, report_pdf_view

urlpatterns = [
    path('', index_page, name='index'),
    path('results/', results_page, name='results'),
    path('upload-resume/', upload_resume, name='upload-resume'),
    path('analyze-resume/<int:resume_id>/', analyze_resume_view, name='analyze-resume'),
    path('match-resume/<int:resume_id>/', match_resume_view, name='match-resume'),
    path('report-pdf/<int:resume_id>/', report_pdf_view, name='report-pdf'),
]
