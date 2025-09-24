from django.db import models


class Resume(models.Model):
    file = models.FileField(upload_to="resumes/")
    extracted_text = models.TextField(blank=True, null=True)
    analysis_report = models.JSONField(blank=True, null=True)

    def __str__(self):
        return f"Resume {self.pk}"
