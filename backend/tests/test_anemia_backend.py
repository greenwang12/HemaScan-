"""
Backend tests for Anemia Screening App (MobileNetV2 pipeline).
Covers: health, auth, screenings CRUD with real MobileNetV2 + Grad-CAM,
admin/models, admin/export (zip), 6-class nail probs, fusion strategies.
"""
import os
import io
import base64
import uuid
import zipfile
import pytest
import requests

from conftest import API, ADMIN_EMAIL, ADMIN_PASSWORD


# ---------------- Health ----------------
class TestHealth:
    def test_health_ok(self, api_client):
        r = api_client.get(f"{API}/health", timeout=15)
        assert r.status_code == 200
        data = r.json()
        assert data.get("ok") is True
        assert data.get("service") == "anemia-screening"


# ---------------- Auth ----------------
class TestAuth:
    def test_register_new_user(self, api_client):
        email = f"TEST_user_{uuid.uuid4().hex[:8]}@example.com"
        r = api_client.post(f"{API}/auth/register",
                            json={"name": "Test User", "email": email, "password": "Passw0rd!"},
                            timeout=20)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["email"] == email.lower()
        assert data["role"] == "user"
        assert isinstance(data.get("token"), str) and len(data["token"]) > 20
        assert "password_hash" not in data
        assert "access_token" in r.cookies

    def test_register_duplicate_email(self, api_client):
        email = f"TEST_dup_{uuid.uuid4().hex[:8]}@example.com"
        r1 = api_client.post(f"{API}/auth/register",
                             json={"name": "Dup", "email": email, "password": "Passw0rd!"}, timeout=20)
        assert r1.status_code == 200
        r2 = api_client.post(f"{API}/auth/register",
                             json={"name": "Dup", "email": email, "password": "Passw0rd!"}, timeout=20)
        assert r2.status_code == 400

    def test_login_admin_success(self, api_client):
        r = api_client.post(f"{API}/auth/login",
                            json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD}, timeout=20)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["email"] == ADMIN_EMAIL
        assert data["role"] == "admin"
        assert "token" in data

    def test_login_invalid(self, api_client):
        r = api_client.post(f"{API}/auth/login",
                            json={"email": ADMIN_EMAIL, "password": "WrongPassword!"}, timeout=20)
        assert r.status_code == 401

    def test_me_with_token(self, admin_client):
        r = admin_client.get(f"{API}/auth/me", timeout=20)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["email"] == ADMIN_EMAIL
        assert "password_hash" not in data
        assert "_id" not in data

    def test_me_without_token(self, api_client):
        r = api_client.get(f"{API}/auth/me", timeout=20)
        assert r.status_code == 401


# ---------------- Admin Models endpoint ----------------
class TestAdminModels:
    def test_models_loaded_admin(self, admin_client):
        r = admin_client.get(f"{API}/admin/models", timeout=20)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data.get("eye_loaded") is True, f"eye not loaded: {data}"
        assert data.get("nail_loaded") is True, f"nail not loaded: {data}"
        assert data.get("eye_size_mb") and data["eye_size_mb"] > 0
        assert data.get("nail_size_mb") and data["nail_size_mb"] > 0

    def test_models_forbidden_for_non_admin(self, user_client):
        r = user_client.get(f"{API}/admin/models", timeout=20)
        assert r.status_code == 403


# ---------------- Screenings (MobileNetV2 pipeline) ----------------
NAIL_CLASS_KEYS = {
    "acral_lentiginous_melanoma", "healthy_nail", "onychogryphosis",
    "blue_finger", "clubbing", "pitting",
}


def _assert_modality_result(res: dict, modality: str):
    assert res is not None
    # core keys
    for k in ("risk_percent", "risk_label", "confidence", "key_findings",
              "attention_regions", "quality",
              "gradcam_heatmap_base64", "gradcam_overlay_base64", "gradcam_layer",
              "engine"):
        assert k in res, f"{modality}: missing key {k} (have {list(res.keys())[:20]})"
    assert res["engine"] == "mobilenetv2", \
        f"{modality} fell back to {res['engine']!r} (expected mobilenetv2)"
    assert 0 <= res["risk_percent"] <= 100
    assert res["risk_label"] in ("Low", "Moderate", "High")
    assert isinstance(res["key_findings"], list)
    assert isinstance(res["attention_regions"], list)
    assert isinstance(res["quality"], dict)
    # gradcam payloads non-empty base64
    assert isinstance(res["gradcam_heatmap_base64"], str) and len(res["gradcam_heatmap_base64"]) > 100
    assert isinstance(res["gradcam_overlay_base64"], str) and len(res["gradcam_overlay_base64"]) > 100
    assert isinstance(res["gradcam_layer"], str) and len(res["gradcam_layer"]) > 0


class TestScreenings:
    def test_create_no_images_400(self, admin_client):
        r = admin_client.post(f"{API}/screenings", json={}, timeout=20)
        assert r.status_code == 400

    def test_create_eye_and_nail_mobilenetv2(self, admin_client, sample_eye_image_b64, sample_nail_image_b64):
        payload = {
            "eye_image_base64": sample_eye_image_b64,
            "nail_image_base64": sample_nail_image_b64,
            "patient_name": "TEST_Patient",
            "patient_age": 30,
            "patient_sex": "F",
            "notes": "automated test - mobilenetv2",
        }
        r = admin_client.post(f"{API}/screenings", json=payload, timeout=180)
        assert r.status_code == 200, f"status={r.status_code} body={r.text[:600]}"
        data = r.json()
        assert "id" in data
        _assert_modality_result(data["eye_result"], "eye")
        _assert_modality_result(data["nail_result"], "nail")

        # nail-specific: model_extras.class_probs has all 6 classes summing ~1
        nail_extras = data["nail_result"].get("model_extras") or {}
        cp = nail_extras.get("class_probs") or {}
        assert set(cp.keys()) == NAIL_CLASS_KEYS, f"class_probs keys={list(cp.keys())}"
        total = sum(cp.values())
        assert 0.95 <= total <= 1.05, f"class_probs sum={total}"

        # fusion
        fusion = data["fusion_result"]
        assert fusion is not None
        for k in ("risk_percent", "risk_label", "confidence", "modalities_used", "strategy"):
            assert k in fusion, f"fusion missing {k}: {fusion}"
        assert set(fusion["modalities_used"]) == {"eye", "nail"}
        # strategy can be 'noisy-or + conf-avg' or 'meta-logreg' (if meta head trained)
        assert "noisy-or" in fusion["strategy"] or "meta" in fusion["strategy"], \
            f"unexpected fusion strategy: {fusion['strategy']}"
        rp = fusion["risk_percent"]
        expected = "Low" if rp < 35 else ("Moderate" if rp <= 65 else "High")
        assert fusion["risk_label"] == expected
        pytest.created_screening_id = data["id"]

    def test_create_eye_only(self, admin_client, sample_eye_image_b64):
        r = admin_client.post(f"{API}/screenings",
                              json={"eye_image_base64": sample_eye_image_b64, "patient_name": "TEST_eye_only"},
                              timeout=180)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["eye_result"] is not None
        assert data["nail_result"] is None
        assert data["fusion_result"]["strategy"] == "eye-only"
        # cleanup
        admin_client.delete(f"{API}/screenings/{data['id']}", timeout=20)

    def test_create_nail_only(self, admin_client, sample_nail_image_b64):
        r = admin_client.post(f"{API}/screenings",
                              json={"nail_image_base64": sample_nail_image_b64, "patient_name": "TEST_nail_only"},
                              timeout=180)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["eye_result"] is None
        assert data["nail_result"] is not None
        assert data["fusion_result"]["strategy"] == "nail-only"
        admin_client.delete(f"{API}/screenings/{data['id']}", timeout=20)

    def test_blurry_image_quality_fails(self, admin_client, blurry_image_b64):
        r = admin_client.post(f"{API}/screenings",
                              json={"eye_image_base64": blurry_image_b64, "patient_name": "TEST_blurry"},
                              timeout=180)
        assert r.status_code == 200, r.text
        data = r.json()
        eye = data["eye_result"]
        q = eye.get("quality") or {}
        # Quality should flag as failed and provide issues, but a valid prediction is still returned
        assert q.get("passed") is False, f"expected quality.passed=False for blurry image, got {q}"
        assert isinstance(q.get("issues"), list) and len(q["issues"]) >= 1
        assert 0 <= eye["risk_percent"] <= 100
        admin_client.delete(f"{API}/screenings/{data['id']}", timeout=20)

    def test_list_excludes_images(self, admin_client):
        r = admin_client.get(f"{API}/screenings", timeout=20)
        assert r.status_code == 200
        items = r.json()
        assert isinstance(items, list) and len(items) >= 1
        for item in items:
            assert "eye_image_base64" not in item
            assert "nail_image_base64" not in item
            assert "_id" not in item

    def test_get_single_full(self, admin_client):
        sid = getattr(pytest, "created_screening_id", None)
        if not sid:
            pytest.skip("no screening id")
        r = admin_client.get(f"{API}/screenings/{sid}", timeout=20)
        assert r.status_code == 200
        d = r.json()
        assert d["id"] == sid
        assert d.get("eye_image_base64") and d.get("nail_image_base64")
        assert d["eye_result"].get("gradcam_heatmap_base64")
        assert d["nail_result"].get("gradcam_heatmap_base64")

    def test_delete_screening(self, admin_client):
        sid = getattr(pytest, "created_screening_id", None)
        if not sid:
            pytest.skip("no screening id")
        r = admin_client.delete(f"{API}/screenings/{sid}", timeout=20)
        assert r.status_code == 200
        r2 = admin_client.get(f"{API}/screenings/{sid}", timeout=20)
        assert r2.status_code == 404


# ---------------- Admin Export (zip) ----------------
class TestAdminExport:
    def test_export_forbidden_for_non_admin(self, user_client):
        r = user_client.get(f"{API}/admin/export", timeout=60)
        assert r.status_code == 403

    def test_export_bearer_zip(self, admin_client):
        r = admin_client.get(f"{API}/admin/export", timeout=180, stream=False)
        assert r.status_code == 200, r.text[:300]
        ct = r.headers.get("content-type", "")
        cd = r.headers.get("content-disposition", "")
        assert "application/zip" in ct, f"content-type={ct}"
        assert "attachment" in cd.lower(), f"content-disposition={cd}"
        # verify zip structure
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        names = zf.namelist()
        assert any(n.startswith("hemascan/") for n in names), "missing hemascan/ prefix"
        # required files
        for required in ("hemascan/backend/server.py",
                         "hemascan/backend/ml/pipeline.py",
                         "hemascan/frontend/src/App.js"):
            assert required in names, f"missing {required} in zip (have {len(names)} files)"

    def test_export_query_token(self, admin_token):
        r = requests.get(f"{API}/admin/export?token={admin_token}", timeout=180)
        assert r.status_code == 200
        assert "application/zip" in r.headers.get("content-type", "")
