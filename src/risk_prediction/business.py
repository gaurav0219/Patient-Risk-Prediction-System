"""Business-facing risk interpretation and action mapping."""

from __future__ import annotations

from collections import OrderedDict


ACTION_PLAYBOOK = {
    "Contract": "Offer a contract upgrade or loyalty incentive to reduce month-to-month churn exposure.",
    "PaymentMethod": "Encourage autopay or a lower-friction payment option to reduce payment-related drop-off.",
    "tenure": "Trigger an onboarding or retention journey for early-tenure customers.",
    "tenure_bucket": "Trigger an onboarding or retention journey for early-tenure customers.",
    "MonthlyCharges": "Review pricing sensitivity and propose a better-fit plan or bundle discount.",
    "TotalCharges": "Review pricing sensitivity and propose a better-fit plan or bundle discount.",
    "monthly_charge_per_service": "Check whether the customer is paying too much for the number of services actually used.",
    "contract_term_months": "Offer a longer-term plan with a retention incentive if the relationship is still early.",
    "InternetService": "Review service-quality satisfaction and offer a right-sized connectivity bundle.",
    "TechSupport": "Proactively offer support outreach or premium support enrollment.",
    "OnlineSecurity": "Promote security add-ons to deepen stickiness and trust.",
    "OnlineBackup": "Recommend backup or continuity features that improve account attachment.",
    "DeviceProtection": "Recommend device protection to increase perceived value.",
    "PaperlessBilling": "Audit billing communication and payment friction for this account.",
    "services_subscribed": "Bundle adjacent services to improve engagement and reduce attrition risk.",
    "support_services_subscribed": "Promote support-oriented add-ons to increase perceived value.",
    "streaming_services_subscribed": "Cross-sell content or engagement bundles for higher platform stickiness.",
    "has_fiber_optic": "Investigate whether higher-cost premium service needs a value or quality intervention.",
    "is_electronic_check": "Offer incentives to switch away from electronic check to autopay options.",
    "autopay_enabled": "Use autopay enrollment as a retention lever for customers with billing friction.",
    "is_paperless_and_electronic": "Simplify billing experience and proactively confirm payment reliability.",
    "is_new_customer": "Route to a first-90-days retention workflow.",
    "total_charges_missing": "Treat this account like a newly activated customer and trigger onboarding support.",
    "service_support_gap": "Recommend support or protection add-ons to close the service-support gap.",
}


def risk_band(probability: float) -> str:
    """Map churn probability to a business-friendly risk segment."""

    if probability >= 0.75:
        return "critical"
    if probability >= 0.55:
        return "high"
    if probability >= 0.35:
        return "medium"
    return "low"


def recommended_actions(drivers: list[dict]) -> list[str]:
    """Convert model drivers into a deduplicated action list."""

    actions: "OrderedDict[str, None]" = OrderedDict()
    for driver in drivers:
        if driver["impact"] <= 0:
            continue
        action = ACTION_PLAYBOOK.get(driver["feature"])
        if action:
            actions[action] = None
        if len(actions) >= 3:
            break

    if not actions:
        actions["Keep the account in a light-touch monitoring segment and re-score on the next refresh."] = None
    return list(actions.keys())
