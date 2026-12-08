import json
from random import Random

import _common
from spindle_runner.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from spindle_runner.runtime import download_checkpoint
from transformers import AutoTokenizer

TRACE = _common.REPO / "bench/prompts/shared_prefix_v1.jsonl"
DOMAINS = {
    "store": {
        "billing": "The same payment appears twice on my card statement.",
        "shipping": "The carrier marked the package delivered but nothing was outside.",
        "account": "I cannot sign in after changing the email address on my profile.",
        "return": "I received the correct item but need to send it back for a refund.",
    },
    "library": {
        "loan": "My borrowed book is due tomorrow and I want to renew it.",
        "event": "I need to register for the reading group on Saturday.",
        "research": "I am looking for newspaper articles from the city archive.",
        "access": "My library card is active but I cannot open the digital catalog.",
    },
    "campus": {
        "registration": "The introductory course is full and I need to get on the waitlist.",
        "housing": "The radiator in my dorm room has stopped working.",
        "aid": "My grant is missing from the term's tuition invoice.",
        "transcript": "I need an official copy of my grades for an application.",
    },
    "office": {
        "facilities": "The conference room projector turns off during presentations.",
        "payroll": "My last paycheck did not include the hours I recorded.",
        "access": "My employee badge no longer opens the office door.",
        "equipment": "My laptop battery has swollen and needs replacing.",
    },
}
RULES = (
    "Classify by what first needs to happen to resolve the case.",
    "Treat background details as context unless they change the action needed.",
    "Use the narrowest listed label supported by the facts in the latest message.",
    "When two examples seem related, choose the one whose immediate problem matches.",
    "A past incident that was already resolved should not decide the category.",
    "Interpret paraphrases and everyday descriptions using the same criteria as the examples.",
    "Use the user's goal when their description includes several possible next actions.",
    "Words that appear in more than one example are weak evidence on their own.",
    "A follow-up question belongs with the still open issue that prompted it.",
    "Prioritize the most concrete symptom if the customer cannot name the cause.",
    "Descriptions of dates and locations help interpret the case without defining its routing.",
    "A request for a status update belongs with the department responsible for the task.",
    "Route requests about a completed action based on the correction being asked for.",
    "Use the underlying task if the user names a department that is unrelated to the problem.",
    "An earlier reference number can identify the case without determining the category.",
    "Treat impact and urgency as context for routing and base the label on the action.",
    "If information is repeated, count the repeated detail as a single piece of evidence.",
    "Approach short informal descriptions just as you approach a complete written report.",
    "Accept descriptions of the problem in the customer's own words and infer the closest label.",
    "Select the label attached to the instruction that would lead to the appropriate team.",
    "Read the entire message once before using examples to decide where to send it.",
    "A category can cover a new symptom as long as the intended outcome belongs to that team.",
    "Apply the same routing logic to a question, a report, and a request for help.",
    "If an issue changed, route the current issue using the latest stated outcome.",
)
CONTEXT = (
    "I checked the information I had before writing and wanted to make sure the request goes to the right team.",
    "I can send more details later if they are needed to figure out what happened in this case.",
    "I tried to find the right form first but was unsure which category to choose in the menu.",
    "This is the first time I have submitted a message through this channel for this issue.",
    "Please use the routing code so I know where to send any follow up information.",
)


def main():
    rng = Random(6008)
    tokenizer = AutoTokenizer.from_pretrained(
        download_checkpoint(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    )
    systems = {}
    for domain, cases in DOMAINS.items():
        examples = " ".join(
            f"Example for {label}: {message}" for label, message in cases.items()
        )
        intro = f"You route {domain} support requests. Allowed labels: {', '.join(cases)}. {examples}"
        chosen = []
        for rule in rng.sample(RULES, len(RULES)):
            chosen.append(rule)
            system = " ".join(
                (intro, *chosen, "Return only one label with no punctuation.")
            )
            if len(tokenizer.encode(system)) >= 390:
                break
        assert 390 <= len(tokenizer.encode(system)) <= 415
        systems[domain] = system

    order = list(DOMAINS) * 16
    rng.shuffle(order)
    rows = []
    for index, domain in enumerate(order):
        label, issue = rng.choice(list(DOMAINS[domain].items()))
        user = " ".join((issue, *rng.sample(CONTEXT, rng.randint(1, 3))))
        assert 20 <= len(tokenizer.encode(user)) <= 80, (label, user)
        rows.append(
            json.dumps(
                {
                    "id": f"shared-{index:02}",
                    "messages": [
                        {"role": "system", "content": systems[domain]},
                        {"role": "user", "content": user},
                    ],
                }
            )
        )
    TRACE.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
