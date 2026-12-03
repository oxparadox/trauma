from prometheus_client import Histogram, Counter, Gauge

request_duration = Histogram(
    'classify_request_duration_seconds',
    'The latency of the actions',
    ['query_type', 'result'],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
)

bert_duration = Histogram(
    'bert_duration_seconds',
    'Time spent on BERT classifier HTTP call',
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
)

reranker_duration = Histogram(
    'reranker_duration_seconds',
    'Time spent on LLM reranker call',
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)
)

taxonomy_duration = Histogram(
    'taxonomy_duration_seconds',
    'Time spent on taxonomy fallback LLM call',
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)
)

classification_source_total = Counter(
    'classification_source_total',
    'Classifications by cascade layer',
    ['source'],
)

taxonomy_article_index_total = Counter(
    'taxonomy_article_index_total',
    'Target taxonomy article index resolutions',
    ['result'],
)

nomatch_total = Counter(
    'nomatch_total',
    'Number of noMatch results by source',
    ['source'],  # "threshold" or "reranker"
)

low_confidence_total = Counter(
    'low_confidence_total',
    'Number of classifications below confidence threshold',
)

openai_errors_total = Counter(
    'openai_errors_total',
    'Number of OpenAI API errors',
    ['error_type'],  # "rate_limit", "timeout", "api_error", "response_error"
)

dependency_retries_total = Counter(
    'dependency_retries_total',
    'Number of retried calls to external dependencies',
    ['resource'],  # "bert"
)

classify_rejected_total = Counter(
    'classify_rejected_total',
    'Number of /classify requests rejected due to in-flight limit',
    ['reason'],  # "max_in_flight"
)

classify_in_flight = Gauge(
    'classify_in_flight',
    'Number of /classify requests currently being processed',
)
