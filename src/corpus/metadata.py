SOURCE_METADATA = {
    "AshtavakraGita": {
        "source_id": "ashtavakra_gita",
        "source_name": "Ashtavakra Gita",
        "content_type": "philosophical_text",
    },

    "Ramayana": {
        "source_id": "ramayana",
        "source_name": "Ramayana",
        "content_type": "epic",
    },

    "SriRukminiKalyanam": {
        "source_id": "rukmini_kalyanam",
        "source_name": "Sri Rukmini Kalyanam",
        "content_type": "story",
    },

    "Stories-of-Shiva-Parvati": {
        "source_id": "shiva_parvati_stories",
        "source_name": "Stories of Shiva and Parvati",
        "content_type": "story",
    },

    "Upanishads": {
        "source_id": "upanishads",
        "source_name": "Upanishads",
        "content_type": "philosophical_text",
    },

    "Vidur-Niti": {
        "source_id": "vidur_niti",
        "source_name": "Vidur Niti",
        "content_type": "ethical_teaching",
    },

    "Yoga-Vasishta": {
        "source_id": "yoga_vasishta",
        "source_name": "Yoga Vasishta",
        "content_type": "philosophical_text",
    },

    "Srimad-Bhagavatam": {
        "source_id": "srimad_bhagavatam",
        "source_name": "Srimad Bhagavatam",
        "content_type": "purana",
    },
}


def get_source_metadata(file_stem: str):
    """
    Return metadata for a processed file.
    """

    if file_stem in SOURCE_METADATA:
        return SOURCE_METADATA[file_stem]

    return {
        "source_id": file_stem.lower().replace(" ", "_"),
        "source_name": file_stem,
        "content_type": "unknown",
    }