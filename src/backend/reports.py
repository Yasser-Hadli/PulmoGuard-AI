"""Preliminary exam reports: draft, edition by the doctor, validation and PDF export."""
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, StringConstraints
from sqlalchemy import select

from .agents import percent, vision_notes
from .auth import AccountRead, folder_access
from .database import SessionFactory
from .exams import get_exam
from .imaging import exam_dir
from .models import Account, Exam, PatientFolder, Report

router = APIRouter(prefix="/folders/{folder_id}/exams/{exam_id}/report", tags=["reports"])
Access = Annotated[AccountRead, Depends(folder_access)]
Opinion = Literal["pending", "agree", "disagree", "uncertain"]
OPINIONS = {"pending": "À renseigner", "agree": "D’accord avec l’analyse automatique",
            "disagree": "En désaccord avec l’analyse automatique", "uncertain": "Incertain, avis complémentaire utile"}
DISCLAIMER = ("Document préliminaire produit par un prototype de recherche. Il ne constitue pas un diagnostic et "
              "ne remplace pas la lecture de la radiographie par un médecin.")


class ReportUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=6000)]
    comment: Annotated[str, StringConstraints(strip_whitespace=True, max_length=3000)] = ""
    opinion: Opinion = "pending"


class ReportRead(BaseModel):
    id: UUID
    exam_id: UUID
    status: Literal["draft", "validated"]
    opinion: Opinion
    content: str
    comment: str
    author: str
    validated_by: str | None
    created_at: datetime
    updated_at: datetime
    validated_at: datetime | None


def summarize(outputs: dict) -> str:
    """Write the draft from the stored results only."""
    score, mask, surface = (outputs.get(name, {}) for name in ("classification", "segmentation", "regression"))
    lines = []
    if score.get("status") == "ok":
        found = "positive" if score["label"] == "positive" else "négative"
        lines.append(f"Classification ({score['model']}) : {found}, score {percent(score['score'], 3)} "
                     f"pour un seuil de {percent(score['threshold'], 3)}.")
    else:
        lines.append("Classification : résultat indisponible.")
    if mask.get("status") == "ok":
        states = {"mask_empty": "aucune zone détectée", "mask_suppressed": "zone retirée par le filtre de classification"}
        found = states.get(mask["mask_state"], f"zone affichée sur {percent(mask['surface_pct'])} % de l’image")
        lines.append(f"Segmentation ({mask['model']}) : {found}.")
    else:
        lines.append("Segmentation : résultat indisponible.")
    if surface.get("status") == "ok":
        lines.append(f"Régression ({surface['model']}) : surface estimée à {percent(surface['surface_pct'])} % de l’image.")
    else:
        lines.append("Régression : résultat indisponible.")
    return "\n".join(lines + vision_notes({"outputs": outputs}))


def find_report(session, folder_id: UUID, exam_id: UUID, *, lock: bool = False) -> tuple[Exam, Report]:
    exam = get_exam(session, folder_id, exam_id)
    query = select(Report).where(Report.exam_id == exam_id)
    report = session.scalar(query.with_for_update() if lock else query)
    if report is None:
        raise HTTPException(404, "Aucun compte rendu pour cet examen.")
    return exam, report


def find_draft(session, folder_id: UUID, exam_id: UUID) -> Report:
    _, report = find_report(session, folder_id, exam_id, lock=True)
    if report.status == "validated":
        raise HTTPException(409, "Ce compte rendu est validé, il ne peut plus être modifié.")
    return report


def payload(session, report: Report) -> ReportRead:
    def name(account_id: UUID | None) -> str | None:
        return session.scalar(select(Account.display_name).where(Account.id == account_id)) if account_id else None

    return ReportRead(
        **{key: getattr(report, key) for key in ("id", "exam_id", "status", "opinion", "content", "comment",
                                                 "created_at", "updated_at", "validated_at")},
        author=name(report.author_id) or "", validated_by=name(report.validated_by),
    )


@router.get("")
def read_report(folder_id: UUID, exam_id: UUID, _: Access) -> ReportRead | None:
    with SessionFactory() as session:
        get_exam(session, folder_id, exam_id)
        report = session.scalar(select(Report).where(Report.exam_id == exam_id))
        return payload(session, report) if report else None


@router.post("", status_code=201)
def create_report(folder_id: UUID, exam_id: UUID, account: Access) -> ReportRead:
    with SessionFactory.begin() as session:
        # Lock the exam so that a double click creates a single report.
        exam = get_exam(session, folder_id, exam_id, lock=True)
        if exam.status not in {"complete", "partial"}:
            raise HTTPException(409, "L’analyse de cette radiographie n’est pas terminée.")
        if session.scalar(select(Report.id).where(Report.exam_id == exam_id)):
            raise HTTPException(409, "Un compte rendu existe déjà pour cet examen.")
        report = Report(exam_id=exam_id, author_id=account.id, content=summarize(exam.outputs), results=exam.outputs)
        session.add(report)
        session.flush()
        session.refresh(report)
        return payload(session, report)


@router.put("")
def update_report(folder_id: UUID, exam_id: UUID, data: ReportUpdate, _: Access) -> ReportRead:
    with SessionFactory.begin() as session:
        report = find_draft(session, folder_id, exam_id)
        report.content, report.comment, report.opinion = data.content, data.comment, data.opinion
        report.updated_at = datetime.now(timezone.utc)
        session.flush()
        return payload(session, report)


@router.post("/validate")
def validate_report(folder_id: UUID, exam_id: UUID, account: Access) -> ReportRead:
    with SessionFactory.begin() as session:
        report = find_draft(session, folder_id, exam_id)
        if report.opinion == "pending":
            raise HTTPException(409, "Indique ton avis sur l’analyse avant de valider.")
        if report.opinion == "disagree" and not report.comment:
            raise HTTPException(409, "Explique ton désaccord dans le commentaire avant de valider.")
        report.status, report.validated_by = "validated", account.id
        report.validated_at = report.updated_at = datetime.now(timezone.utc)
        session.flush()
        return payload(session, report)


def build_pdf(folder: PatientFolder, exam: Exam, report: ReportRead) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table

    base = getSampleStyleSheet()
    text = ParagraphStyle("text", parent=base["BodyText"], fontSize=10, leading=14)
    title = ParagraphStyle("title", parent=base["Title"], fontSize=18, alignment=0, textColor=colors.HexColor("#006b60"))
    heading = ParagraphStyle("heading", parent=base["Heading2"], fontSize=12, spaceBefore=10)
    note = ParagraphStyle("note", parent=text, fontSize=8.5, leading=11, textColor=colors.HexColor("#56706e"))

    def paragraphs(value: str) -> list:
        return [Paragraph(escape(line), text) for line in value.splitlines() if line.strip()]

    def day(value: datetime) -> str:
        return value.strftime("%d/%m/%Y")

    validated = report.status == "validated"
    state = (f"Validé par {report.validated_by} le {day(report.validated_at)}" if validated
             else "BROUILLON, non validé par un médecin")
    story = [
        Paragraph("Compte rendu préliminaire", title),
        Table([[Paragraph(escape(label), note), Paragraph(escape(value), text)] for label, value in (
            ("Patient", f"{folder.first_name} {folder.last_name}"),
            ("Date de naissance", folder.date_of_birth.strftime("%d/%m/%Y")),
            ("Examen", f"{exam.filename}, envoyé le {day(exam.created_at)}"),
            ("État", state),
        )], colWidths=[38 * mm, 132 * mm], style=[("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]),
        Spacer(1, 4 * mm),
    ]
    previews = [Image(str(path), width=80 * mm, height=80 * mm, kind="proportional")
                for kind in ("original", "overlay") if (path := exam_dir(exam.id) / f"{kind}.png").is_file()]
    if previews:
        story.append(Table([previews], hAlign="LEFT", style=[("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        story.append(Paragraph("À gauche, la radiographie. À droite, la zone proposée par le modèle."
                               if len(previews) == 2 else "Radiographie.", note))
    story += [Paragraph("Résultats", heading), *paragraphs(report.content),
              Paragraph("Avis du médecin", heading), Paragraph(escape(OPINIONS[report.opinion]), text)]
    if report.comment:
        story += [Paragraph("Commentaire", heading), *paragraphs(report.comment)]
    story += [Spacer(1, 8 * mm), Paragraph(escape(DISCLAIMER), note)]
    output = BytesIO()
    SimpleDocTemplate(output, pagesize=A4, title="Compte rendu préliminaire", author="PulmoGuard AI",
                      leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm).build(story)
    return output.getvalue()


@router.get("/pdf")
def export_pdf(folder_id: UUID, exam_id: UUID, _: Access) -> Response:
    with SessionFactory() as session:
        exam, report = find_report(session, folder_id, exam_id)
        document = build_pdf(session.get(PatientFolder, folder_id), exam, payload(session, report))
    return Response(document, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="compte-rendu-{str(exam_id)[:8]}.pdf"',
        "Cache-Control": "private, no-store",
    })
