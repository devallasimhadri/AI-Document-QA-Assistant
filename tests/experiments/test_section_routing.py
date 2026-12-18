
from vector_store import create_vector_store


# --------------------------------------------------
# Step 1: Connect to existing ChromaDB
# --------------------------------------------------

vector_store = create_vector_store()


# --------------------------------------------------
# Step 2: Define section routing rules
# --------------------------------------------------

def route_question(question):
    """
    Detect the most relevant resume section
    based on question keywords.
    """

    q = question.lower()

    # Experience / Internship
    experience_keywords = [
        "internship",
        "intern",
        "company",
        "work experience",
        "job role",
        "professional experience",
        "worked",
        "employment",
    ]

    # Education
    education_keywords = [
        "college",
        "university",
        "degree",
        "education",
        "b.tech",
        "graduation",
        "graduate",
        "qualification",
    ]

    # Technical Skills
    skills_keywords = [
        "technical skills",
        "programming language",
        "framework",
        "database",
        "technology",
        "skills",
        "tools",
        "python",
        "django",
        "react",
        "mysql",
        "sql",
    ]

    # Projects
    project_keywords = [
        "project",
        "bookstore",
        "weather app",
        "weather api",
        "application",
        "developed",
        "built",
        "features",
    ]

    # Certifications
    certification_keywords = [
        "certification",
        "certifications",
        "certificate",
        "certificates",
    ]

    # Achievement
    achievement_keywords = [
        "achievement",
        "leadership",
        "team",
        "festival",
        "mentor",
        "managed",
    ]

    # Check sections in priority order

    if any(keyword in q for keyword in experience_keywords):
        return "Experience"

    if any(keyword in q for keyword in education_keywords):
        return "Education"

    if any(keyword in q for keyword in skills_keywords):
        return "Technical Skills"

    if any(keyword in q for keyword in project_keywords):
        return "Projects"

    if any(keyword in q for keyword in certification_keywords):
        return "Certifications"

    if any(keyword in q for keyword in achievement_keywords):
        return "Achievement"

    # No matching section
    return None


# --------------------------------------------------
# Step 3: Define test questions
# --------------------------------------------------

questions = [
    "What was my internship role?",
    "Where did I complete my internship?",
    "Which college did I graduate from?",
    "What is my educational qualification?",
    "Which backend framework did I use?",
    "Which database technologies do I know?",
    "What is my Online Bookstore project?",
    "What features did I implement in my Weather API app?",
    "What certifications do I have?",
    "What leadership experience do I have?",
]


# --------------------------------------------------
# Step 4: Run retrieval evaluation
# --------------------------------------------------

for question in questions:

    print("\n" + "=" * 70)

    print("QUESTION:", question)

    # --------------------------------------------------
    # Normal Similarity Search
    # --------------------------------------------------

    normal_results = vector_store.similarity_search(
        question,
        k=3,
        filter={
            "source": "Simhadri_CV.pdf"
        },
    )

    print("\n--- NORMAL SEARCH ---")

    for rank, doc in enumerate(normal_results, start=1):

        print(f"\nRank {rank}")

        print(
            "Section:",
            doc.metadata.get("section")
        )

        print(
            "Content:",
            doc.page_content[:200]
        )

    # --------------------------------------------------
    # Detect target section
    # --------------------------------------------------

    target_section = route_question(question)

    print("\nDetected Section:", target_section)

    # --------------------------------------------------
    # Section-Based Retrieval
    # --------------------------------------------------

    if target_section:

        routed_results = vector_store.similarity_search(
            question,
            k=3,
            filter={
                "$and": [
                    {
                        "source": "Simhadri_CV.pdf"
                    },
                    {
                        "section": target_section
                    },
                ]
            },
        )

    else:

        # Fallback to normal search
        routed_results = normal_results

    # --------------------------------------------------
    # Display routed results
    # --------------------------------------------------

    print("\n--- ROUTED SEARCH ---")

    if routed_results:

        for rank, doc in enumerate(
            routed_results,
            start=1
        ):

            print(f"\nRank {rank}")

            print(
                "Section:",
                doc.metadata.get("section")
            )

            print(
                "Content:",
                doc.page_content[:200]
            )

    else:

        print("No matching chunks found.")

        print("Fallback: Using normal search.")

        for rank, doc in enumerate(
            normal_results,
            start=1
        ):

            print(f"\nRank {rank}")

            print(
                "Section:",
                doc.metadata.get("section")
            )

            print(
                "Content:",
                doc.page_content[:200]
            )


print("\n" + "=" * 70)
print("SECTION ROUTING EXPERIMENT COMPLETED")
