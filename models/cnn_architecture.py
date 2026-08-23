import tensorflow as tf


def build_model(num_classes):
    """
    MobileNetV2 + deep classification head for mango disease detection.

    Architecture improvements over the original single-Dense-layer design:
      • Dense(512) → BN → Dense(256) → BN → Dense(n)  gives the model far more
        capacity to separate 14 fine-grained disease classes.
      • BatchNormalization after each Dense layer stabilises gradients and
        allows a higher learning rate without divergence.
      • L2 regularisation (1e-4) prevents overfitting on the smaller fruit-
        disease classes (Fruit_Alternaria: 335, Fruit_Anthracnose: 258).
      • Dropout rates are tuned down slightly because BN already acts as a
        regulariser.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # frozen during head training (Phase 1)

    reg = tf.keras.regularizers.l2(1e-4)

    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # ── Layer 1 ──
    x = tf.keras.layers.Dense(512, activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4)(x)

    # ── Layer 2 ──
    x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    # ── Output ──
    output = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    return tf.keras.models.Model(inputs=base_model.input, outputs=output)