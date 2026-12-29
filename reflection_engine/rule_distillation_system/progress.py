"""Cooperative observation points, independent of execution or storage."""
def iterations(operation, total, observe=None, *, start=0):
    """Report completed draws at bounded intervals, including top-up draws."""
    for i in range(start, total):
        if observe is not None and (i == start or i % 8 == 0):
            observe(operation, i, total)
        yield i
    if observe is not None:
        observe(operation, total, total)
