"""Example questions shown in the app; their answers are pre-computed into data/demo_answers.json."""

EXAMPLES: dict[str, list[str]] = {
    "💊 Treatment": ["What is the first-line inhaler treatment for moderate COPD?",
                    "How is some dehydration from diarrhoea treated in a child?",
                    "How is septic shock in children managed?"],
    "🚩 Red flags & safety": ["What are the warning signs in dengue?",
                             "Which drugs should be avoided for fever in dengue?",
                             "When is lumbar puncture contraindicated in encephalitis?"],
    "🏥 Referral": ["When should a child with diarrhoea be referred to hospital?",
                   "When should a child with fever be referred to a tertiary care centre?"],
    "🔗 Across STWs": ["Which conditions are treated with ceftriaxone, and at what dose?",
                      "In which conditions is oxygen therapy recommended?"],
}

ALL_EXAMPLES: list[str] = [q for qs in EXAMPLES.values() for q in qs]
