from types import SimpleNamespace

from tests.live.cached_tokens import NOT_REPORTED, CachedTally, cached_tokens


def openai_usage(cached):
    return SimpleNamespace(input_tokens=100, input_tokens_details=SimpleNamespace(cached_tokens=cached))


def anthropic_usage(cached):
    return SimpleNamespace(input_tokens=100, cache_read_input_tokens=cached)


def test_openai_shape():
    assert cached_tokens(openai_usage(64)) == 64


def test_anthropic_shape():
    assert cached_tokens(anthropic_usage(32)) == 32


def test_zero_is_reported():
    assert cached_tokens(openai_usage(0)) == 0
    assert cached_tokens(anthropic_usage(0)) == 0


def test_missing_is_none():
    assert cached_tokens(SimpleNamespace(input_tokens=100)) is None
    assert cached_tokens(anthropic_usage(None)) is None
    assert cached_tokens(SimpleNamespace(input_tokens_details=None)) is None
    assert cached_tokens(None) is None


def test_tally_sums_the_responses_and_passes_them_through():
    tally = CachedTally()
    responses = iter(
        [SimpleNamespace(usage=openai_usage(10)), SimpleNamespace(usage=openai_usage(5))]
    )
    create = tally.wrap(lambda **request: next(responses))
    first, second = create(model="m"), create(model="m")
    assert (first.usage.input_tokens_details.cached_tokens, second.usage.input_tokens_details.cached_tokens) == (10, 5)
    assert tally.total == 15
    assert tally.text() == "15"


def test_tally_without_reports_says_not_reported():
    tally = CachedTally()
    create = tally.wrap(lambda **request: SimpleNamespace(usage=SimpleNamespace(input_tokens=1)))
    create()
    assert tally.total is None
    assert tally.text() == NOT_REPORTED == "not reported"
    assert CachedTally().text() == NOT_REPORTED


def test_tally_counts_only_the_responses_that_report():
    tally = CachedTally()
    responses = iter([SimpleNamespace(usage=SimpleNamespace()), SimpleNamespace(usage=anthropic_usage(7))])
    create = tally.wrap(lambda **request: next(responses))
    create(), create()
    assert tally.total == 7
