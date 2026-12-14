import numpy as np

from backend.app.similarity import get_index

K = 5


def main():
    ids, _titles, genres, X = get_index()
    genres = np.array(genres)

    sims = X @ X.T
    np.fill_diagonal(sims, -np.inf)  # a track is not its own neighbour
    top = np.argsort(-sims, axis=1)[:, :K]

    overall = (genres[top] == genres[:, None]).mean()
    print(f"Precision@{K} over {len(ids)} tracks: {overall:.3f}")
    print(f"Random guessing is about {1 / len(set(genres)):.2f}\n")

    print("Per genre:")
    for g in sorted(set(genres)):
        mask = genres == g
        score = (genres[top[mask]] == g).mean()
        print(f"  {g:10s} {score:.3f}")


if __name__ == "__main__":
    main()
