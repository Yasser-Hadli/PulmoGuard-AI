"""Exercise the running local app with a fictional folder and one demo DICOM."""
from __future__ import annotations

import argparse
import json
from getpass import getpass
from http.cookiejar import CookieJar
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import HTTPCookieProcessor, Request, build_opener
from uuid import uuid4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8020")
    parser.add_argument("--dicom", type=Path, help="DICOM file to use instead of selecting a SIIM demo")
    parser.add_argument("--username", required=True, help="Identifiant du compte médecin de test")
    parser.add_argument("--without-rag", action="store_true")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    opener = build_opener(HTTPCookieProcessor(CookieJar()))

    def call(path: str, payload: dict | None = None) -> dict | list:
        data = json.dumps(payload).encode() if payload is not None else None
        with opener.open(Request(base + path, data=data, headers={"Content-Type": "application/json"}), timeout=100) as response:
            return json.load(response)

    assert call("/health")["database"] == "postgresql"
    account = call("/auth/login", {"username": args.username, "password": getpass("Mot de passe médecin : ")})
    assert account["role"] == "doctor"
    sample = {"first_name": "Nora", "last_name": "Test fictif", "date_of_birth": "1990-01-01"}
    ids = call("/folders", sample)
    folder, thread = ids["folder_id"], ids["conversation_id"]
    other = call("/folders", {**sample, "first_name": "Adam"})["folder_id"]
    exam_route = f"/folders/{folder}/exams"
    started = monotonic()
    if args.dicom:
        boundary = uuid4().hex
        data = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="smoke.dcm"\r\n'
            'Content-Type: application/dicom\r\n\r\n'
        ).encode() + args.dicom.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        upload = Request(base + exam_route, data=data,
                         headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with opener.open(upload, timeout=30) as response:
            exam = json.load(response)
    else:
        cases = call("/demo-cases")
        case = next((candidate for candidate in cases if candidate["label"] == "Positif bien classé"), None)
        if case is None:
            raise RuntimeError("Configure PULMOGUARD_DEMO_DATASET or supply --dicom")
        exam = call(f"{exam_route}/select", {"image_id": case["id"]})
        repeated = call(f"{exam_route}/select", {"image_id": case["id"]})
        assert repeated["id"] == exam["id"]
    identifier = exam["id"]
    try:
        call(f"/folders/{other}/exams/{identifier}")
    except HTTPError as error:
        assert error.code == 404
    else:
        raise AssertionError("Another folder accessed the exam")
    for _ in range(100):
        exam = call(f"{exam_route}/{identifier}")
        if exam["status"] in {"complete", "partial"}:
            break
        sleep(0.3)
    outputs = exam["outputs"]
    assert exam["status"] == "complete", outputs
    assert [outputs[name]["model"] for name in ("classification", "segmentation", "regression")] == ["V8", "V9", "V7b_ft"]
    print(f"Analyse réelle en {monotonic() - started:.2f} s", json.dumps(outputs, ensure_ascii=False))
    for name in ("original", "overlay", "raw-overlay"):
        with opener.open(base + exam["images"][name], timeout=5) as response:
            assert response.read(8) == b"\x89PNG\r\n\x1a\n"

    thread_route = f"/folders/{folder}/conversations/{thread}"
    reply = call(f"{thread_route}/chat", {"content": "Affiche le masque et compare les surfaces", "exam_id": identifier})
    assert reply["assistant_message"]["details"]["routes"] == ["vision"]
    assert call(f"{thread_route}/messages")[-1]["id"] == reply["assistant_message"]["id"]
    if not args.without_rag:
        started = monotonic()
        reply = call(f"{thread_route}/chat", {"content": "Dans l’annexe A3 du BTS, quels patients sont explicitement exclus de la question de recherche ?"})
        block = reply["assistant_message"]["details"]["blocks"][0]
        assert block["type"] == "documentary" and block["sources"], block
        assert all(source["doc_id"] == "bts_a3_air_leak_2023" for source in block["sources"])
        assert any(source.get("citation") for source in block["sources"]), block
        print(f"Réponse BTS citée en {monotonic() - started:.2f} s", block["text"])
    call("/auth/logout", {})


if __name__ == "__main__":
    main()
