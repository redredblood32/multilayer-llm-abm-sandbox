"""One semantic population rule for cohorts and label statistics."""


def eligibility(row):
    """Return eligibility and coverage without inventing absent semantic labels.

    Historical snapshots without a status table retain their observed population,
    explicitly marked unknown. A loaded status table requires a frozen profile.
    """
    status = row.get('semantic_status')
    available = row.get('status_available', status is not None)
    if not available:
        return dict(eligible=True, status='unknown',
                    reason='Answers without recorded semantic status')
    if status == 'frozen':
        return dict(eligible=True, status='frozen', reason=None)
    return dict(eligible=False, status=status or 'missing',
                reason='Semantic profile unavailable')
