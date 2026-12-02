"""Graph partitions of a square matrix from its stored nonzero coordinates."""


def components(n, entries):
    """Strongly connected components of the stored graph in topological order."""
    forward = [[] for _ in range(n)]
    reverse = [[] for _ in range(n)]
    for row, col in entries:
        if row != col:
            forward[row].append(col)
            reverse[col].append(row)

    # Kosaraju's finish times use an explicit stack, even on long paths.
    seen = set()
    finished = []
    for vertex in range(n):
        if vertex in seen:
            continue
        seen.add(vertex)
        frames = [(vertex, iter(forward[vertex]))]
        while frames:
            current, neighbours = frames[-1]
            child = next(neighbours, None)
            if child is None:
                finished.append(current)
                frames.pop()
            elif child not in seen:
                seen.add(child)
                frames.append((child, iter(forward[child])))

    seen.clear()
    blocks = []
    for vertex in reversed(finished):
        if vertex in seen:
            continue
        block = []
        stack = [vertex]
        seen.add(vertex)
        while stack:
            current = stack.pop()
            block.append(current)
            for child in reverse[current]:
                if child not in seen:
                    seen.add(child)
                    stack.append(child)
        blocks.append(sorted(block))
    return blocks


def permutation_triangular(n, entries):
    """Check whether a simultaneous row/column permutation triangularizes A.

    An edge is structural: an unknown polynomial counts as present. The
    strictly off-diagonal graph must be acyclic. Validate the proposed
    ordering against the original coordinates before using the diagonal.
    """
    above = below = False
    for row, col in entries:
        above |= row < col
        below |= col < row
    if not (above and below):
        return True
    blocks = components(n, entries)
    if any(len(block) != 1 for block in blocks):
        return False
    order = {block[0]: rank for rank, block in enumerate(blocks)}
    if (len(blocks) != n or order.keys() != set(range(n))
            or any(order[row] >= order[col] for row, col in entries if row != col)):
        raise RuntimeError("invalid triangular matrix permutation")
    return True
