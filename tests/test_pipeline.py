from src.recommender import BiasModel, generate_demo_data, temporal_split


def test_temporal_split_and_prediction():
    ratings, _ = generate_demo_data(users=20, movies=30, seed=7)
    train, test = temporal_split(ratings)
    assert len(train) + len(test) == len(ratings)
    assert test.groupby("user_id").size().max() == 2
    prediction = BiasModel().fit(train).predict(1, 1)
    assert 1 <= prediction <= 5
