def generate_explanations(entities, results):
    explanations = []
    for policy in results:
        name = policy.get("name", "Unnamed Policy")
        company = policy.get("company", "Unknown Company")
        coverage = ", ".join(policy.get("coverage", []))
        conditions = ", ".join(policy.get("conditions", []))

        explanation = f"{name} by {company} offers {coverage or 'general'} coverage"
        if conditions:
            explanation += f" suitable for {conditions}"

        if entities.get("coverage"):
            explanation += f" and includes {', '.join(entities['coverage'])} benefits."
        explanation += f" (Premium: {policy.get('premium', 'N/A')})"

        explanations.append({"policy": name, "explanation": explanation})
    return explanations
