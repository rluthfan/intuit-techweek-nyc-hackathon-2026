"""Column groups and constants derived from data_dictionary.csv."""

# --- Column groups ---

BUSINESS_IDENTITY = [
    "business_id", "applicant_id", "sector", "geography_region",
    "vintage_years", "employee_count_bucket",
]

SELF_REPORTED = [
    "stated_annual_revenue", "stated_time_in_business",
    "requested_amount", "intended_use_of_funds",
]

BANK_FEED = [
    "has_linked_bank_feed",
    "observed_monthly_revenue_avg_3mo", "observed_revenue_trend_3mo",
    "observed_revenue_volatility", "observed_cash_balance_p10",
    "observed_overdraft_count_3mo", "payroll_regularity_score",
]

BUREAU_CREDIT = [
    "aggregate_credit_utilization", "recent_inquiries_count_6mo",
    "existing_debt_obligations", "owner_personal_credit_band",
    "days_since_last_external_decline",
]

PLATFORM_ENGAGEMENT = [
    "account_age_days", "platform_active_months", "bookkeeping_recency_days",
    "invoice_payment_delinquency_rate", "prior_loans_count",
    "prior_loans_default_count", "prior_loans_amount_total",
]

APPLICATION_CONTEXT = [
    "application_timestamp", "application_channel",
    "multi_lender_inquiry_count_30d", "days_since_last_inquiry_elsewhere",
    "repeat_application_count", "requested_amount_to_observed_revenue",
]

PRIOR_UNDERWRITER = [
    "prior_underwriter_score", "prior_decision", "prior_approved_amount",
]

OUTCOME = [
    "default_flag", "days_to_default", "days_to_full_repayment",
    "repayment_status", "final_recovered_amount", "observation_status",
]

# --- Intervenable features (valid targets for Deliverable C) ---
# Source: intervenable=True rows in data_dictionary.csv

INTERVENABLE_FEATURES: frozenset[str] = frozenset({
    "stated_annual_revenue",
    "stated_time_in_business",
    "requested_amount",
    "observed_monthly_revenue_avg_3mo",
    "observed_revenue_trend_3mo",
    "observed_revenue_volatility",
    "observed_cash_balance_p10",
    "observed_overdraft_count_3mo",
    "payroll_regularity_score",
    "aggregate_credit_utilization",
    "recent_inquiries_count_6mo",
    "existing_debt_obligations",
    "owner_personal_credit_band",
    "invoice_payment_delinquency_rate",
    "application_channel",
    "multi_lender_inquiry_count_30d",
})

# --- Modelling feature set (excludes IDs, timestamp, outcomes) ---

FEATURE_COLS: list[str] = [
    # business identity (no IDs)
    "sector", "geography_region", "vintage_years", "employee_count_bucket",
    # self-reported
    "stated_annual_revenue", "stated_time_in_business",
    "requested_amount", "intended_use_of_funds",
    # bank feed
    "has_linked_bank_feed",
    "observed_monthly_revenue_avg_3mo", "observed_revenue_trend_3mo",
    "observed_revenue_volatility", "observed_cash_balance_p10",
    "observed_overdraft_count_3mo", "payroll_regularity_score",
    # bureau credit
    "aggregate_credit_utilization", "recent_inquiries_count_6mo",
    "existing_debt_obligations", "owner_personal_credit_band",
    "days_since_last_external_decline",
    # platform engagement
    "account_age_days", "platform_active_months", "bookkeeping_recency_days",
    "invoice_payment_delinquency_rate", "prior_loans_count",
    "prior_loans_default_count", "prior_loans_amount_total",
    # application context (no timestamp)
    "application_channel", "multi_lender_inquiry_count_30d",
    "days_since_last_inquiry_elsewhere", "repeat_application_count",
    "requested_amount_to_observed_revenue",
    # prior underwriter signals
    "prior_underwriter_score", "prior_approved_amount",
]

CATEGORICAL_COLS: list[str] = [
    "sector", "geography_region", "employee_count_bucket",
    "intended_use_of_funds", "application_channel",
    "owner_personal_credit_band",
]

TARGET_COL: str = "default_flag"
APPROVED_COL: str = "prior_decision"   # "approved" or "declined"
DURATION_COL: str = "days_to_default"  # used for survival model
EVENT_COL: str = "default_flag"

# --- Loan product constants ---

LOAN_TERM_DAYS: int = 60
APR: float = 0.35
ORIGINATION_FEE_RATE: float = 0.03
