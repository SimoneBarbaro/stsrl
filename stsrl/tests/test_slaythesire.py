import slaythespire

def run_all_tests():
    # Create a new Ironclad game context
    ctx = slaythespire.GameContext(slaythespire.CharacterClass.IRONCLAD, 0, 0)

    # Get available actions
    actions = ctx.get_available_actions()
    assert isinstance(actions, list)
    assert len(actions) > 0

    # Execute an action
    action = actions[0]
    ctx.execute(action)

    # Test bindings methods (repeat action, skip reset)
    actions = ctx.get_available_actions()
    assert isinstance(actions, list)
    action = actions[0]
    ctx.execute(action)
    if hasattr(ctx, 'encode_game'):
        game_encoding = ctx.encode_game()
        assert hasattr(game_encoding, '__len__')
        assert len(game_encoding) > 0

if __name__ == "__main__":
    run_all_tests()
    print("All tests passed.")