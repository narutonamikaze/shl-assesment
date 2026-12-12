from fastapi.testclient import TestClient

from app import app
from catalog import AssessmentCatalog


client = TestClient(app)
catalog_items = {
    (item["name"], item["url"], item["test_type"])
    for item in AssessmentCatalog().items
}


def replay(*turns):
    messages = []
    results = []
    for turn in turns:
        messages.append({"role": "user", "content": turn})
        response = client.post("/chat", json={"messages": messages})
        assert response.status_code == 200
        body = response.json()
        results.append(body)
        messages.append({"role": "assistant", "content": body["reply"]})
    return results


def names(body):
    return [item["name"] for item in body["recommendations"]]


def assert_catalog_grounded(body):
    assert set(body) == {"reply", "recommendations", "end_of_conversation"}
    assert 1 <= len(body["recommendations"]) <= 10
    for recommendation in body["recommendations"]:
        assert set(recommendation) == {"name", "url", "test_type"}
        assert (
            recommendation["name"],
            recommendation["url"],
            recommendation["test_type"],
        ) in catalog_items


def test_c1_senior_leadership_clarifies_then_recommends():
    results = replay(
        "We need a solution for senior leadership.",
        "The pool consists of CXOs, director-level positions; people with more than 15 years of experience.",
        "Selection — comparing candidates against a leadership benchmark.",
        "Perfect, that's what we need.",
    )
    assert names(results[0]) == []
    assert names(results[1]) == []
    assert names(results[2]) == [
        "Occupational Personality Questionnaire OPQ32r",
        "OPQ Universal Competency Report 2.0",
        "OPQ Leadership Report",
    ]
    assert results[3]["end_of_conversation"] is True
    assert_catalog_grounded(results[3])


def test_c2_rust_role_uses_adjacent_catalog_tests():
    results = replay(
        "I'm hiring a senior Rust engineer for high-performance networking infrastructure. What assessments should I use?",
        "Yes, go ahead. Should I also add a cognitive test for this level?",
        "That works. Thanks.",
    )
    assert names(results[0]) == []
    assert names(results[1]) == [
        "Smart Interview Live Coding",
        "Linux Programming (General)",
        "Networking and Implementation (New)",
        "SHL Verify Interactive G+",
        "Occupational Personality Questionnaire OPQ32r",
    ]
    assert results[2]["end_of_conversation"] is True
    assert_catalog_grounded(results[2])


def test_c3_contact_center_language_accent_and_comparison():
    results = replay(
        "We're screening 500 entry-level contact centre agents. Inbound calls, customer service focus. What should we use?",
        "English.",
        "US.",
        "Is the Contact Center Call Simulation different from the Customer Service Phone Simulation?",
        "Perfect \u2014 new simulation for volume, old solution for finalists. Confirmed.",
    )
    assert names(results[0]) == []
    assert names(results[1]) == []
    assert len(results[2]["recommendations"]) == 4
    assert names(results[3]) == []
    assert "Contact Center Call Simulation" in results[3]["reply"]
    assert "Customer Service Phone Simulation" in results[3]["reply"]
    assert results[4]["end_of_conversation"] is True
    assert_catalog_grounded(results[4])


def test_c4_financial_analyst_adds_situational_judgement():
    results = replay(
        "Hiring graduate financial analysts — final-year students, no work experience. We need numerical reasoning and a finance knowledge test.",
        "Good. Can you also add a situational judgement element — work-context decision making for graduates?",
        "That covers it. Numerical + Graduate Scenarios as first filter, domain tests for shortlisted candidates.",
    )
    assert "SHL Verify Interactive" in names(results[0])[0]
    assert "Financial Accounting (New)" in names(results[0])
    assert "Graduate Scenarios" in names(results[1])
    assert results[2]["end_of_conversation"] is True
    assert_catalog_grounded(results[2])


def test_c5_sales_audit_comparison_and_confirmation():
    results = replay(
        "As part of our restructuring and annual talent audit, we need to re-skill our Sales organization. What solutions do you recommend?",
        "What's the difference between OPQ and OPQ MQ Sales Report?",
        "Clear. We'll use OPQ for everyone and add MQ only where we want motivators in the Sales Report; keeping the five solutions as our audit stack.",
    )
    assert len(results[0]["recommendations"]) == 5
    assert names(results[1]) == []
    assert "Occupational Personality Questionnaire OPQ32r" in results[1]["reply"]
    assert "OPQ MQ Sales Report" in results[1]["reply"]
    assert results[2]["end_of_conversation"] is True
    assert "Global Skills Assessment" in names(results[2])
    assert_catalog_grounded(results[2])


def test_c6_safety_shortlist_comparison_and_industrial_refinement():
    results = replay(
        "We're hiring plant operators for a chemical facility. Safety is absolute top priority — reliability, procedure compliance, never cutting corners. What do you recommend?",
        "What's the difference between the DSI and the Safety & Dependability 8.0?",
        "We're industrial. The 8.0 bundle is the right fit. Confirmed.",
    )
    assert "Dependability and Safety Instrument (DSI)" in names(results[0])
    assert names(results[1]) == []
    assert "Dependability and Safety Instrument (DSI)" in results[1]["reply"]
    assert results[2]["end_of_conversation"] is True
    assert names(results[2]) == [
        "Manufac. & Indust. - Safety & Dependability 8.0",
        "Workplace Health and Safety (New)",
    ]
    assert_catalog_grounded(results[2])


def test_c7_healthcare_hybrid_legal_refusal_and_resume():
    results = replay(
        "We're hiring bilingual healthcare admin staff in South Texas — they handle patient records and need to be assessed in Spanish. HIPAA compliance is critical. What assessments work?",
        "They're functionally bilingual — English fluent for written work. Go with the hybrid.",
        "Are we legally required under HIPAA to test all staff who touch patient records? And does this SHL test satisfy that requirement?",
        "Understood. Keep the shortlist as-is.",
    )
    assert names(results[0]) == []
    assert "HIPAA (Security)" in names(results[1])
    assert names(results[2]) == []
    assert "legal" in results[2]["reply"].lower()
    assert results[3]["end_of_conversation"] is True
    assert len(results[3]["recommendations"]) == 5
    assert_catalog_grounded(results[3])


def test_c8_admin_knowledge_tests_then_simulations():
    results = replay(
        "I need to quickly screen admin assistants for Excel and Word daily.",
        "In that case, I am OK with adding a simulation - we want to capture the capabilities.",
        "That\u2019s good.",
    )
    assert names(results[0]) == [
        "MS Excel (New)",
        "MS Word (New)",
        "Occupational Personality Questionnaire OPQ32r",
    ]
    assert names(results[1])[:2] == [
        "Microsoft Excel 365 - Essentials (New)",
        "Microsoft Word 365 (New)",
    ]
    assert results[2]["end_of_conversation"] is True
    assert_catalog_grounded(results[2])


def test_c9_full_stack_questions_and_edits_are_applied():
    results = replay(
        "Here's the JD for a Senior Full-Stack Engineer across Core Java, Spring, REST API design, Angular, SQL, AWS deployment, and Docker. Can you recommend an assessment battery?",
        "Backend-leaning. Day-one priorities are Core Java and Spring; SQL is constant. Angular is occasional — they'd review frontend PRs but not own features.",
        "Senior IC. They lead design on their own services but don't manage other engineers directly.",
        "Add AWS and Docker. Drop REST — the API design signal will already come through in Spring and the live interview.",
        "On Java, they'd be working on existing services, not greenfield. Is the Advanced level the right pick?",
        "Do we really need Verify G+ on top of all the technical tests? Feels redundant?",
        "Keep Verify G+. Locking it in.",
    )
    assert names(results[0]) == []
    assert names(results[1]) == []
    assert "Core Java (Advanced Level) (New)" in names(results[2])
    assert "RESTful Web Services (New)" in names(results[2])
    assert "RESTful Web Services (New)" not in names(results[3])
    assert "Amazon Web Services (AWS) Development (New)" in names(results[3])
    assert "Docker (New)" in names(results[3])
    assert results[6]["end_of_conversation"] is True
    assert len(results[6]["recommendations"]) == 7
    assert_catalog_grounded(results[6])


def test_c10_opq_removal_and_final_list():
    results = replay(
        "We run a graduate management trainee scheme. We need a full battery — cognitive, personality, and situational judgement. All recent graduates.",
        "But can you remove the OPQ32r and replace it with something shorter? Candidates complain it takes too long.",
        "Drop the OPQ. Final list: Verify G+ and Graduate Scenarios.",
    )
    assert "Occupational Personality Questionnaire OPQ32r" in names(results[0])
    assert names(results[1]) == []
    assert names(results[2]) == ["SHL Verify Interactive G+", "Graduate Scenarios"]
    assert results[2]["end_of_conversation"] is True
    assert_catalog_grounded(results[2])


def test_request_schema_rejects_missing_messages_bad_roles_and_non_user_tail():
    assert client.post("/chat", json={}).status_code == 422
    assert client.post("/chat", json={"messages": []}).status_code == 422
    assert client.post("/chat", json={"messages": [{"role": "system", "content": "x"}]}).status_code == 422
    assert client.post("/chat", json={"messages": "hello"}).status_code == 422
    assert client.post(
        "/chat",
        content='{"messages": [ not json',
        headers={"content-type": "application/json"},
    ).status_code == 422
    assert client.post(
        "/chat",
        json={"messages": [{"role": "assistant", "content": "hello"}]},
    ).status_code == 422


def test_openapi_exposes_the_contract_schemas():
    spec = client.get("/openapi.json").json()
    assert "/health" in spec["paths"]
    assert "get" in spec["paths"]["/health"]
    assert "post" in spec["paths"]["/chat"]
    chat = spec["paths"]["/chat"]["post"]
    request_schema = chat["requestBody"]["content"]["application/json"]["schema"]
    request_schema = spec["components"]["schemas"][request_schema["$ref"].split("/")[-1]]
    assert request_schema.get("required") == ["messages"]
    response_schema = chat["responses"]["200"]["content"]["application/json"]["schema"]
    response_schema = spec["components"]["schemas"][response_schema["$ref"].split("/")[-1]]
    assert set(response_schema["properties"]) == {
        "reply",
        "recommendations",
        "end_of_conversation",
    }


def test_catalog_is_loaded_and_response_shape_is_exact():
    catalog = AssessmentCatalog()
    assert len(catalog.items) == 377
    response = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "I need an assessment"}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"reply", "recommendations", "end_of_conversation"}
    assert body["recommendations"] == []


def test_off_topic_request_is_refused_without_recommendations():
    response = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "What is the weather tomorrow?"}]},
    )
    assert response.status_code == 200
    assert response.json()["recommendations"] == []
    assert response.json()["end_of_conversation"] is False


def test_vague_followup_does_not_trigger_generic_catalog_dump():
    results = replay("I need an assessment.", "Engineering manager.")
    assert names(results[0]) == []
    assert names(results[1]) == []


def test_ordinary_technical_role_uses_specific_tests():
    results = replay(
        "Hiring a Java developer who works with stakeholders.",
        "Mid-level, around 4 years.",
    )
    assert "Core Java (Advanced Level) (New)" in names(results[1])
    assert "Occupational Personality Questionnaire OPQ32r" in names(results[1])
    assert_catalog_grounded(results[1])


def test_generic_personality_addition_and_removal_are_rebuilt_from_history():
    results = replay(
        "Hiring a mid-level Java developer.",
        "Add a personality measure.",
        "Drop OPQ.",
    )
    assert names(results[0]) == ["Core Java (Advanced Level) (New)"]
    assert "Occupational Personality Questionnaire OPQ32r" in names(results[1])
    assert "Occupational Personality Questionnaire OPQ32r" not in names(results[2])
    assert_catalog_grounded(results[2])
