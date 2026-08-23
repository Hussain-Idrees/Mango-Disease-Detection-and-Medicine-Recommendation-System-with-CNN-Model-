from db.db_helper import get_medicine


def test_known_disease_has_medicine():
	info = get_medicine("Fruit_Healthy")

	assert info["medicine"] == "No treatment needed"
	assert info["dosage"] == "-"
	assert "healthy" in info["usage"].lower()