#include <iterator>
#include <algorithm>

using namespace std;

double sq_euclidean_distance(int d, int i, int j, double * X) {

    double distance = 0;
    for (int k = 0; k < d; k++) {
        distance += pow(X[i * d + k] - X[j * d + k], 2);
    }
    return distance;
}

void k_centers_cy(int m, int n, int d,
                  double * X,
                  double * closest_dist_sq,
                  int * result) {

    int center_id = 0;
    result[0] = center_id;

    for (int i = 0; i < n; i++) {
        closest_dist_sq[i] = sq_euclidean_distance(d, i, center_id, X);
    }

    for (int c = 1; c < m; c++) {

        center_id = distance(closest_dist_sq, max_element(closest_dist_sq, closest_dist_sq + n));

        for (int i = 0; i < n; i++) {
            closest_dist_sq[i] = min(sq_euclidean_distance(d, i, center_id, X), closest_dist_sq[i]);
        }

        result[c] = center_id;
    }
}