
def hill_climbing(func, start, step_size=0.01, max_iterations=1000):

    current_position = start
    current_value = func(current_position)

    for i in range(max_iterations):

        # Check the right side
        next_position_positive = current_position + step_size
        next_value_positive = func(next_position_positive)

        # Check the left side
        next_position_negative = current_position - step_size
        next_value_negative = func(next_position_negative)

        # Move right if it is better
        if next_value_positive > current_value and next_value_positive >= next_value_negative:
            current_position = next_position_positive
            current_value = next_value_positive

        # Otherwise, move left if it is better
        elif next_value_negative > current_value and next_value_negative > next_value_positive:
            current_position = next_position_negative
            current_value = next_value_negative

        # Stop if neither direction is better
        else:
            break

    return current_position, current_value


# Take function as input
func_str = input("Enter a function of x: ")

# Convert string into a function
func = lambda x: eval(func_str)

# Take starting position
start = float(input("Enter starting value: "))

# Run Hill Climbing
maxima, max_value = hill_climbing(func, start)

print("The maxima is at x =", maxima)
print("The maximum value obtained is", max_value)
