# Experiment-1
import tensorflow as tf

# 1. Create tensors
tensor_a = tf.constant([1, 2, 3])
tensor_b = tf.ones([2, 2])
print("Tensor A:", tensor_a.numpy())

# 2. Tensor manipulation (Eager Execution is default)
tensor_c = tf.add(tensor_a, [4, 5, 6])
tensor_d = tf.reshape(tensor_b, [-1]) # Reshape to a 1D tensor

# 3. Computation graph (Simple math)
result = tf.reduce_sum(tensor_c)

print("Result of addition:", tensor_c.numpy())
print("Result of reduction:", result.numpy())