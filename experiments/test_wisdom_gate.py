from src.retrieval.wisdom_gate import WisdomRelevanceGate


gate = WisdomRelevanceGate()


questions = [

    # Clearly wisdom-related
    "I'm confused whether I should stay in this relationship or move on.",
    "I failed after working really hard and I don't know how to handle it.",
    "How can I stop overthinking things I cannot control?",
    "My friend betrayed me. Should I forgive them?",
    "How do I deal with anger?",
    "What is the meaning of dharma?",

    # Borderline / ambiguous
    "I don't know which career path I should choose.",
    "How can I become successful in my career?",
    "I am struggling to balance my career and family.",
    "How can I stay motivated after repeated failures?",
    "How can I improve my concentration while studying?",
    "Why do I keep comparing myself with other people?",
    "How can I stop worrying about my future?",
    "How do I handle pressure from my parents?",
    "I have everything I wanted but I still feel empty.",

    # Clearly general/technical
    "What is the capital of Japan?",
    "What is the difference between Python and Java?",
    "How do I create a dataframe using pandas?",
    "What is a primary key in SQL?",
    "What is machine learning?",
    "What is an API?"
]


for question in questions:

    result = gate.check(question)

    print("\n" + "=" * 70)
    print("QUESTION:", question)

    print(
        "Wisdom relevant:",
        result["wisdom_relevant"]
    )

    print(
        "Wisdom score:",
        round(result["wisdom_score"], 4)
    )

    print(
        "General score:",
        round(result["general_score"], 4)
    )

    print(
        "Margin:",
        round(result["margin"], 4)
    )
    print("Category:", result["category"])