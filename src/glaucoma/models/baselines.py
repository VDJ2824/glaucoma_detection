"""Optional standalone synopsis VGG baselines; never added to the core registry."""
BASELINE_APPLICATIONS = {'vgg16': 'VGG16', 'vgg19': 'VGG19'}
BASELINE_HEAD = {'pooling':'global_average', 'hidden_units':128, 'hidden_activation':'relu',
                 'dropout':0.5, 'units':2, 'activation':'softmax'}


def build_baseline(model_name='vgg16', weights='imagenet', input_shape=(224,224,3)):
    if model_name not in BASELINE_APPLICATIONS or tuple(input_shape) != (224,224,3):
        raise ValueError('Select vgg16/vgg19 with input (224,224,3)')
    if weights not in ('imagenet', None):
        raise ValueError('weights must be imagenet or None for offline verification')
    import tensorflow as tf
    backbone = getattr(tf.keras.applications, BASELINE_APPLICATIONS[model_name])(
        include_top=False, weights=weights, input_shape=tuple(input_shape))
    backbone.trainable = False
    inputs = tf.keras.Input(shape=tuple(input_shape), name='preprocessed_image')
    features = backbone(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name='global_average_pool')(features)
    features = tf.keras.layers.Dense(128, activation='relu', name='baseline_hidden')(features)
    features = tf.keras.layers.Dropout(0.5, name='baseline_dropout')(features)
    outputs = tf.keras.layers.Dense(2, activation='softmax', name='class_probabilities')(features)
    return tf.keras.Model(inputs, outputs, name=model_name)


def offline_smoke(model_name='vgg16'):
    """Synthetic forward/loss/trainability check with weights=None, never fit."""
    import numpy as np
    import tensorflow as tf
    from glaucoma.data.preprocessing import normalize
    from glaucoma.training.classification import glaucoma_scores
    from glaucoma.training.trainer import configure_stage, layer_trainability
    model=build_baseline(model_name,weights=None)
    image=np.full((224,224,3),128,dtype=np.uint8)
    tensor=normalize(image,model_name)[None]
    output=model(tensor,training=False).numpy()
    glaucoma_scores(output,units=2)
    loss=tf.keras.losses.SparseCategoricalCrossentropy()(tf.constant([1]),output)
    if not np.isfinite(float(loss)):
        raise ValueError('Synthetic sparse categorical loss is nonfinite')
    configure_stage(model,'stage1',classifier='softmax')
    first=layer_trainability(model)
    configure_stage(model,'stage2',classifier='softmax')
    second=layer_trainability(model)
    result={'status':'passed','initialization':'None (offline only)','output_shape':list(output.shape),
            'class_1':'glaucoma','labels':'integer 0/1; sparse categorical crossentropy',
            'stage1_trainability':first,'stage2_trainability':second,
            'note':'Synthetic verification, not measured ACRIMA performance'}
    del model
    tf.keras.backend.clear_session()
    return result
