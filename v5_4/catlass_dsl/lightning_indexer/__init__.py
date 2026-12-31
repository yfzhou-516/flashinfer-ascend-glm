"""CATLASS DSL kernels for LightningIndexer."""


def prepare_launch(compiled):
    """LightningIndexer passes tensor owners followed by live integer scalars."""
    from flashinfer.catlass_dsl._launcher import PreparedLaunch

    launch = PreparedLaunch(compiled, op="glm_v5.lightning_indexer")

    def submit(arguments, tensors, *, block_num):
        if not launch.try_replay(tensors, arguments[len(tensors) :], block_num=block_num):
            launch(arguments, tensors, block_num=block_num)

    return submit
