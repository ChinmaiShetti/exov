
def minimax(node, depth, alpha, beta, maximizingPlayer):

    # Base condition: if leaf node is reached
    if depth == 0 or isinstance(node, int):
        return node

    # MAX player's turn
    if maximizingPlayer:

        max_value = float('-inf')

        for child in node:

            value = minimax(child, depth - 1, alpha, beta, False)

            if value > max_value:
                max_value = value

            if max_value > alpha:
                alpha = max_value

            if beta <= alpha:
                break

        return max_value

    # MIN player's turn
    else:

        min_value = float('inf')

        for child in node:

            value = minimax(child, depth - 1, alpha, beta, True)

            if value < min_value:
                min_value = value

            if min_value < beta:
                beta = min_value

            if beta <= alpha:
                break

        return min_value


def build_tree(flat_tree, depth):

    if depth == 0:
        return flat_tree.pop(0)

    children = []

    for i in range(2):
        child = build_tree(flat_tree, depth - 1)
        children.append(child)

    return children


# Main program

flattened_tree = list(map(int, input("Enter leaf values: ").split()))

depth = int(input("Enter the depth of the tree: "))

game_tree = build_tree(flattened_tree, depth)

alpha = float('-inf')
beta = float('inf')

evaluated_value = minimax(game_tree, depth, alpha, beta, True)

print("Evaluated Value:", evaluated_value)
