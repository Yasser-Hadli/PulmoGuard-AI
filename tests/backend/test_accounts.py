from datetime import date

from src.backend import auth


def sign_in(http, username, password):
    return http.post("/auth/login", json={"username": username, "password": password})


def as_admin(http):
    auth.store_account(auth.AccountCreate(username="admin", display_name="Admin", password="test-admin-password"), "admin")
    assert sign_in(http, "admin", "test-admin-password").status_code == 200


def test_doctor_changes_password_and_other_sessions_close(client):
    http, _ = client
    other_session = http.cookies.get(auth.COOKIE)
    assert sign_in(http, "doctor-one", "test-password-one").status_code == 200
    http.cookies.clear()
    elsewhere = {"Cookie": f"{auth.COOKIE}={other_session}"}
    assert http.get("/auth/me", headers=elsewhere).status_code == 401  # replaced by the second sign-in
    sign_in(http, "doctor-one", "test-password-one")
    first = http.cookies.get(auth.COOKIE)
    http.cookies.clear()
    sign_in(http, "doctor-one", "test-password-one")
    wrong = {"current_password": "wrong", "new_password": "a-new-long-password"}
    assert http.post("/auth/password", json=wrong).status_code == 400
    assert http.post("/auth/password", json={**wrong, "current_password": "test-password-one"}).status_code == 204
    assert http.get("/auth/me").status_code == 200
    http.cookies.clear()
    assert http.get("/auth/me", headers={"Cookie": f"{auth.COOKIE}={first}"}).status_code == 401
    assert sign_in(http, "doctor-one", "test-password-one").status_code == 401
    assert sign_in(http, "doctor-one", "a-new-long-password").status_code == 200


def test_admin_manages_doctors_and_the_journal_records_it(client):
    http, _ = client
    doctor_cookie = {"Cookie": f"{auth.COOKIE}={http.cookies.get(auth.COOKIE)}"}
    doctor_id = http.get("/auth/me").json()["id"]
    folder = http.post("/folders", json={"first_name": "Nora", "last_name": "Fictif", "date_of_birth": "1990-01-01"}).json()
    for path in ("/admin/journal", "/admin/doctors"):
        assert http.get(path).status_code == 403
    assert http.patch(f"/admin/doctors/{doctor_id}", json={"active": False}).status_code == 403
    assert http.post(f"/admin/doctors/{doctor_id}/password", json={"password": "another-password"}).status_code == 403
    http.cookies.clear()
    as_admin(http)
    second = http.post("/admin/doctors", json={"username": "doctor-two", "display_name": "Médecin 2",
                                             "password": "test-password-two"}).json()
    owner = f"/admin/folders/{folder['folder_id']}/owner"
    assert http.patch(owner, json={"doctor_id": second["id"]}).status_code == 204
    assert http.patch(f"/admin/doctors/{doctor_id}", json={"active": False}).status_code == 204
    assert http.patch(owner, json={"doctor_id": doctor_id}).status_code == 409
    assert http.post(f"/admin/doctors/{second['id']}/password", json={"password": "replacement-password"}).status_code == 204

    actions = [entry["action"] for entry in http.get("/admin/journal").json()]
    assert sorted(actions) == ["doctor_created", "doctor_disabled", "folder_transferred", "password_reset"]
    moved = next(entry for entry in http.get("/admin/journal").json() if entry["action"] == "folder_transferred")
    assert (moved["doctor"], moved["patient"]) == ("Médecin 2", "Nora Fictif")
    assert len(http.get("/admin/journal", params={"doctor_id": doctor_id}).json()) == 1
    assert http.get("/admin/journal", params={"end": date(2020, 1, 1).isoformat()}).json() == []

    http.cookies.clear()
    assert http.get("/auth/me", headers=doctor_cookie).status_code == 401
    assert sign_in(http, "doctor-one", "test-password-one").status_code == 403
    assert sign_in(http, "doctor-two", "test-password-two").status_code == 401
    assert sign_in(http, "doctor-two", "replacement-password").status_code == 200
    assert [item["id"] for item in http.get("/folders").json()] == [folder["folder_id"]]


def test_failed_logins_do_not_lock_another_account(client):
    http, _ = client
    codes = [sign_in(http, "someone-else", "wrong").status_code for _ in range(auth.LOGIN_LIMIT + 1)]
    assert codes == [401] * auth.LOGIN_LIMIT + [429]
    assert sign_in(http, "doctor-one", "test-password-one").status_code == 200


def test_invalid_username_is_explained_without_echoing_the_password(client):
    http, _ = client
    as_admin(http)
    response = http.post("/admin/doctors", json={"username": "dr ali", "display_name": "Ali", "password": "secret-password"})
    assert response.status_code == 422
    assert "sans espace" in response.json()["detail"]
    assert "secret-password" not in response.text
