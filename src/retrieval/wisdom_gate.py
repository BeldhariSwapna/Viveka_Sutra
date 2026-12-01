
import re
import numpy as np

from src.retrieval.embedder import WisdomEmbedder


class WisdomRelevanceGate:

    def __init__(
        self,
        threshold=0.55,
        margin=0.15,
        embedder=None
    ):

        print("Loading Wisdom Relevance Gate...")

        self.embedder = embedder or WisdomEmbedder()

        self.threshold = threshold
        self.margin = margin

        # =====================================================
        # 1. WISDOM-RELATED EXAMPLES
        # =====================================================

        self.wisdom_examples = [

            # Emotional challenges
            "I am confused about my relationship.",
            "Should I stay in this relationship or move on?",
            "How do I deal with a breakup?",
            "How can I overcome emotional attachment?",
            "How do I stop overthinking?",
            "I am feeling lonely and disconnected.",
            "How do I deal with sadness?",
            "I am afraid of the future.",
            "How can I develop inner peace?",
            "How do I handle disappointment?",

            # Failure and challenges
            "I failed in my exam. What should I do?",
            "I failed even though I worked very hard.",
            "How should I handle rejection?",
            "How can I overcome failure?",
            "How do I remain patient during difficult times?",
            "How should I respond when life does not go as planned?",
            "How can I accept things I cannot control?",

            # Relationships
            "How do I handle problems with my parents?",
            "My friend betrayed me. How should I deal with it?",
            "How should I respond to people who hurt me?",
            "How can I maintain healthy relationships?",
            "How do I handle misunderstandings?",

            # Self-development
            "How can I control my anger?",
            "How can I develop patience?",
            "How can I become more disciplined?",
            "How do I overcome jealousy?",
            "How can I develop self-control?",
            "How can I become mentally strong?",
            "How do I find purpose in life?",
            "How can I improve myself?",
            "How should I make difficult decisions?",

            # Moral and philosophical questions
            "What should I do when I face a difficult moral decision?",
            "How do I deal with attachment and desire?",
            "How can I become more detached?",
            "What does karma mean in life?",
            "What is the meaning of dharma?",
            "What is self realization?",
            "How can I understand the purpose of life?",
            "How can I overcome ego?",
            "How can I develop equanimity?",

            # Telugu-English mixed examples
            "I failed in my exam. Ippudu em cheyyali?",
            "Naku future gurinchi chala confusion ga undi.",
            "How can I control my kopam?",
            "Nenu overthinking ela control cheyyali?",
            "How can I develop patience in my life?",
            "Naku life lo purpose ardham avatledu.",
            "How should I handle relationship problems?",
            "How can I stay strong during difficult situations?"
        ]

        # =====================================================
        # 2. GENERAL KNOWLEDGE EXAMPLES
        # =====================================================

        self.general_examples = [

            # General knowledge
            "What is the capital of India?",
            "What is the capital of Japan?",
            "What is the population of India?",
            "Who is the Prime Minister of India?",
            "Who is the president of the United States?",
            "When did India get independence?",
            "Who is the Chief Minister?",
            "Who is the current president?",
            "What is the national animal of India?",
            "Who invented the telephone?",

            # Programming
            "What is Python?",
            "What is Java?",
            "What is the difference between Python and Java?",
            "How do I install pandas?",
            "How do I create a dataframe in pandas?",
            "What is SQL?",
            "How do I write a SQL query?",
            "What is a primary key?",
            "What is a foreign key?",
            "Write a Python program for sorting.",

            # Technology
            "How does a computer work?",
            "What is machine learning?",
            "What is artificial intelligence?",
            "What is an API?",
            "How does HTTP work?",
            "Explain cloud computing.",

            # Mathematics and science
            "What is two plus two?",
            "What is 25 multiplied by 40?",
            "Explain Newton's laws.",
            "What is photosynthesis?",
            "What is the speed of light?",

            # Current information
            "What is the weather today?",
            "What is the latest cricket score?",
            "What are today's news headlines?",
            "What is the current stock market value?"
        ]

        # =====================================================
        # 3. PHILOSOPHICAL CONCEPTS
        # =====================================================

        self.philosophical_concepts = [

            "detachment",
            "non attachment",
            "vairagya",
            "dharma",
            "karma",
            "self realization",
            "moksha",
            "liberation",
            "atman",
            "atma",
            "brahman",
            "self knowledge",
            "inner peace",
            "consciousness",
            "desire",
            "desires",
            "ego",
            "equanimity",
            "duty",
            "spirituality",
            "indian philosophy",
            "upanishads",
            "bhagavad gita",
            "wisdom",
            "self discipline",
            "life purpose",
            "moral values"
        ]

        # =====================================================
        # 4. PHILOSOPHICAL QUESTION PATTERNS
        # =====================================================

        self.philosophical_question_starts = (
            "what is ",
            "what does ",
            "explain ",
            "meaning of ",
            "define ",
            "how can ",
            "how do ",
            "how should "
        )

        # =====================================================
        # 5. DIRECT GENERAL QUESTION PATTERNS
        # =====================================================

        # These patterns detect factual questions before
        # semantic similarity classification.

        self.general_patterns = [

            # Prime Minister / President / political offices
            r"^(who|what|tell me|name)\b.*\bprime minister\b",
            r"^(who|what|tell me|name)\b.*\bpresident\b",
            r"^(who|what|tell me|name)\b.*\bchief minister\b",
            r"^(who|what|tell me|name)\b.*\bgovernor\b",

            # Capitals and geographical facts
            r"^(what|which|tell me)\b.*\bcapital\b",
            r"^(what|which|tell me)\b.*\bcurrency\b",
            r"^(what|which|tell me)\b.*\bpopulation\b",
            r"^(where|when)\b.*\bindependence\b",

            # Current affairs
            r"^(what|who|where|when|which|tell me)\b.*\b(current|latest|today|recent)\b",
            r"^(what|who|where|when|which|tell me)\b.*\b(news|headlines|cricket score|stock market)\b",
            r"^(what|who|where|when|which|tell me)\b.*\bweather\b",

            # Programming and coding requests
            r"^(write|create|build|generate)\b.*\b(code|program|script|function|class)\b",
            r"^(write|create|build|generate)\b.*\b(python|java|javascript|sql)\b",
            r"^(debug|fix|compile|execute)\b",

            # Specific programming / technology concepts
            r"^(what|explain|define|how)\b.*\b(python|java|javascript|sql|api|http|html|css|react|spring boot|machine learning|artificial intelligence|cloud computing|dataframe|primary key|foreign key)\b",

            # Science and academic factual topics
            r"^(explain|define|what is|what are)\b.*\b(newton.?s laws|photosynthesis|speed of light|gravity|chemical reaction|mitosis|photosynthesis)\b",

            # Direct calculation requests
            r"^(what is|calculate|solve|compute)\b.*\b\d+\b.*(\+|-|\*|/|multiply|multiplied|divided|plus|minus|times)\b",

            # Explicit arithmetic expressions
            r"^\d+\s*[\+\-\*/x×÷]\s*\d+\s*[=?]?$"
        ]

        # =====================================================
        # 6. EMBED EXAMPLES
        # =====================================================

        self.wisdom_embeddings = self._encode_examples(
            self.wisdom_examples
        )

        self.general_embeddings = self._encode_examples(
            self.general_examples
        )

        print("Wisdom Relevance Gate initialized.")

    # =========================================================
    # TEXT NORMALIZATION
    # =========================================================

    @staticmethod
    def normalize_text(query):

        if not isinstance(query, str):
            return ""

        query = query.casefold().strip()

        query = re.sub(
            r"[^\w\s]",
            " ",
            query
        )

        query = re.sub(
            r"\s+",
            " ",
            query
        )

        return query.strip()

    # =========================================================
    # EMBEDDING GENERATION
    # =========================================================

    def _encode_examples(self, examples):

        embeddings = self.embedder.model.encode(
            examples,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return np.asarray(
            embeddings,
            dtype="float32"
        )

    # =========================================================
    # SEMANTIC SIMILARITY
    # =========================================================

    def _similarity(
        self,
        query_embedding,
        example_embeddings
    ):

        scores = np.dot(
            example_embeddings,
            query_embedding
        )

        return float(np.max(scores))

    # =========================================================
    # DIRECT GENERAL QUESTION DETECTION
    # =========================================================

    def _is_direct_general_question(self, query):

        normalized_query = self.normalize_text(query)

        for pattern in self.general_patterns:

            if re.search(
                pattern,
                normalized_query,
                re.IGNORECASE
            ):

                return True

        return False

    # =========================================================
    # DIRECT PHILOSOPHICAL CONCEPT DETECTION
    # =========================================================

    def _is_philosophical_concept(self, query):

        normalized_query = self.normalize_text(query)

        if not normalized_query.startswith(
            self.philosophical_question_starts
        ):

            return False

        return any(

            concept in normalized_query

            for concept in self.philosophical_concepts

        )

    # =========================================================
    # RESULT FORMATTER
    # =========================================================

    @staticmethod
    def _build_result(
        category,
        reason,
        wisdom_score,
        general_score,
        margin
    ):

        return {

            "category": category,

            "wisdom_relevant": category == "wisdom",

            "wisdom_score": float(wisdom_score),

            "general_score": float(general_score),

            "margin": float(margin),

            "reason": reason
        }

    # =========================================================
    # MAIN DOMAIN CLASSIFICATION
    # =========================================================

    def check(self, query):

        if not isinstance(query, str) or not query.strip():

            return self._build_result(
                category="ambiguous",
                reason="empty_or_invalid_query",
                wisdom_score=0.0,
                general_score=0.0,
                margin=0.0
            )

        normalized_query = self.normalize_text(query)

        # =====================================================
        # STEP 1: DIRECT GENERAL QUESTION CHECK
        # =====================================================

        # General factual questions are rejected before
        # semantic similarity and before QueryAnalyzer.

        if self._is_direct_general_question(query):

            print(
                "[WISDOM GATE] Direct general question detected."
            )

            return self._build_result(
                category="general",
                reason="direct_general_pattern_match",
                wisdom_score=0.0,
                general_score=1.0,
                margin=-1.0
            )

        # =====================================================
        # STEP 2: DIRECT PHILOSOPHICAL QUESTION CHECK
        # =====================================================

        if self._is_philosophical_concept(query):

            return self._build_result(
                category="wisdom",
                reason="philosophical_concept",
                wisdom_score=1.0,
                general_score=0.0,
                margin=1.0
            )

        # =====================================================
        # STEP 3: GENERATE QUERY EMBEDDING
        # =====================================================

        query_embedding = self.embedder.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        # =====================================================
        # STEP 4: CALCULATE WISDOM SIMILARITY
        # =====================================================

        wisdom_score = self._similarity(
            query_embedding,
            self.wisdom_embeddings
        )

        # =====================================================
        # STEP 5: CALCULATE GENERAL SIMILARITY
        # =====================================================

        general_score = self._similarity(
            query_embedding,
            self.general_embeddings
        )

        margin = wisdom_score - general_score

        # =====================================================
        # STEP 6: CLASSIFY DOMAIN
        # =====================================================

        if (
            wisdom_score >= self.threshold
            and margin >= self.margin
        ):

            category = "wisdom"
            reason = "semantic_wisdom_match"

        elif (
            general_score >= 0.50
            and margin <= -0.10
        ):

            category = "general"
            reason = "semantic_general_match"

        else:

            category = "ambiguous"
            reason = "uncertain_semantic_match"

        # =====================================================
        # STEP 7: RETURN CLASSIFICATION
        # =====================================================

        return self._build_result(
            category=category,
            reason=reason,
            wisdom_score=wisdom_score,
            general_score=general_score,
            margin=margin
        )
