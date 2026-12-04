def merge_intervals(intervals):
    """Merge all overlapping intervals and return a sorted, non-overlapping list.

    Input is any iterable of [start, end] pairs; the returned list contains
    merged intervals as lists, ordered by start value. Intervals that merely
    touch (end == next start) are combined into a single interval. The input
    is not modified.

    >>> merge_intervals([])
    []
    >>> merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]])
    [[1, 6], [8, 10], [15, 18]]
    >>> merge_intervals([[1, 2], [2, 3], [3, 4]])
    [[1, 4]]
    >>> merge_intervals([[1, 10], [2, 3], [4, 5]])
    [[1, 10]]
    >>> merge_intervals([[3, 4], [1, 2], [2, 5]])
    [[1, 5]]
    """
    if not intervals:
        return []

    ordered = sorted((int(start), int(end)) for start, end in intervals)

    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return merged


if __name__ == "__main__":
    import doctest
    doctest.testmod()
