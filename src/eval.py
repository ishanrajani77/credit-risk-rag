from generate import generate_answer_from_chunks, get_top_chunks

golden_questions = [
    {
        "question": "Within how many days must a Special Mention Account (SMA) be regularized before it's classified as an NPA?",
        "expected_answer": "90 days",
        "expected_source": "Resolution of Stressed Assets Directions, 2025.txt"
    },
    {
        "question": "What must a bank's Management Information System (MIS) enable, per the asset classification framework?",
        "expected_answer": "Early detection of signs of distress at both individual account level and segment level (asset class, industry, geography, size), feeding into a preventive asset quality management framework",
        "expected_source": "Income Recognition, Asset Classification and Provisioning Directions, 2025.txt"
    },
    {
        "question": "On what basis must classification of assets as non-performing be done?",
        "expected_answer": "On objective criteria, ensuring uniform and consistent application, taking into account the degree of well-defined credit weaknesses",
        "expected_source": "Income Recognition, Asset Classification and Provisioning Directions, 2025.txt"
    },
    {
        "question": "Which repository must banks report SMA/NPA account classification to, and how often?",
        "expected_answer": "Central Repository of Information on Large Credits (CRILC), monthly",
        "expected_source": "Resolution of Stressed Assets Directions, 2025.txt"
    },
    {
        "question": "When exactly does SMA/NPA classification take effect in a bank's daily processing?",
        "expected_answer": "As part of the day-end process for the relevant date; the classification date reflects status at the end of that calendar day",
        "expected_source": "Income Recognition, Asset Classification and Provisioning Directions, 2025.txt"
    },
    {
        "question": "What two-part framework must banks maintain for early fraud detection?",
        "expected_answer": "Early Warning Signals (EWS) and Red Flagging of Accounts (RFA)",
        "expected_source": "Master Directions on Fraud Risk Management in Commercial Banks.txt"
    },
    {
        "question": "What must happen before a bank classifies a person or entity as having committed fraud?",
        "expected_answer": "Compliance with principles of natural justice in a time-bound manner, including issuance of a Show Cause Notice (SCN)",
        "expected_source": "Master Directions on Fraud Risk Management in Commercial Banks.txt"
    },
    {
        "question": "How long do banks have to establish their EWS framework after the Fraud Risk Management directions are issued?",
        "expected_answer": "6 months",
        "expected_source": "Master Directions on Fraud Risk Management in Commercial Banks.txt"
    },
]


def main():
    # TODO: loop through `golden_questions`, and for each item:
    #   - print the question and the expected answer/source (so you have
    #     the "correct answer" visible right above the generated one)
    #   - call generate_answer() on the question
    #   - print the generated answer
    #   - print something like "-"*80 as a visual separator between questions
    for i in range(len(golden_questions)):
        # if i not in {0, 3}:
        #     continue
         
        item = golden_questions[i]
        print(f"Q: {item['question']}")
        print(f"Expected answer: {item['expected_answer']}")
        print(f"Expected source: {item['expected_source']}")

        chunks = get_top_chunks(item['question'])
        for c in chunks:
            print(f"  Retrieved [{c['source']}]: {c['text']}...")

        generated_response= generate_answer_from_chunks(item['question'], chunks)
        print(f"Generated: {generated_response}")
        print("-" * 80)

if __name__ == "__main__":
    main()