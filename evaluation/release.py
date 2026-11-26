"""Pin each paper checkpoint to its exported parameter digest."""
MODEL_SHA = {
    "113M":"be7baf670edd43033a05c9bc270dd5f6e9c71c6111ac2dc35dc0520097cb3077",
    "400M":"375f12b8b2f561753db7a71be0b0a93c32586c9410e0b4047a756a375dbeeb45",
    "766M":"3c16901a293fca2aded17500f343e876fd9e56720528376174549a5850562737",
    "1.3B":"e2ee2a58d4c0450fb83323c686f47eaa7bcb4f81cca78f44d40cb",
}


def verify_model(scale, provenance):
    if provenance["model_sha256"] != MODEL_SHA[scale]:
        raise ValueError("Checkpoint does not match the selected paper scale")

