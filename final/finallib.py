import numpy #Import the NumPy library which helps us with vector and matrix math. Every measurement x is a vector with two values, so NumPy lets us store a million measurements in one array and work on all of them at the same time.
import scipy #Import the SciPy library for the complementary error function. This lets the Q function find Gaussian tail probabilities without numerical integration.


def log_likelihood_ratio(x, mu0, S0, mu1, S1):
	#Log likelihood ratio of H1 over H0 for two Gaussians, works when S0 and S1 are different

#Converts the measurements into a 2D array where every row is one measurement. This lets the function take a single measurement or a whole set of them.
	x = numpy.atleast_2d(numpy.asarray(x, dtype=float))

#Converts the means and covariances into arrays that accept decimals
	mu0 = numpy.asarray(mu0, dtype=float)
	mu1 = numpy.asarray(mu1, dtype=float)
	S0 = numpy.asarray(S0, dtype=float)
	S1 = numpy.asarray(S1, dtype=float)

#Inverse of each covariance matrix
	S0_inv = numpy.linalg.inv(S0)
	S1_inv = numpy.linalg.inv(S1)

#Subtracts each mean from every measurement
	d0 = x - mu0
	d1 = x - mu1

#Quadratic term for each hypothesis. Each row is multiplied by the inverse covariance and then by itself again, and the row is summed. This gives one number per measurement.
	quad0 = numpy.sum((d0 @ S0_inv) * d0, axis=1)
	quad1 = numpy.sum((d1 @ S1_inv) * d1, axis=1)

#Log of the ratio of the two determinants. This term cancels when the covariances are equal, but it must be kept when they are not.
	log_det_ratio = numpy.log(numpy.linalg.det(S1) / numpy.linalg.det(S0))

#Log of the H1 density minus the log of the H0 density. The 2 pi terms are the same in both densities so they cancel. A positive value means decide H1.
	return -0.5 * quad1 + 0.5 * quad0 - 0.5 * log_det_ratio


def linear_discriminant(x, mu0, mu1, S):
	#Linear detector score for the equal covariance case, a positive value means decide H1

#Converts the measurements into a 2D array where every row is one measurement
	x = numpy.atleast_2d(numpy.asarray(x, dtype=float))

#Converts the means and the shared covariance into arrays that accept decimals
	mu0 = numpy.asarray(mu0, dtype=float)
	mu1 = numpy.asarray(mu1, dtype=float)
	S = numpy.asarray(S, dtype=float)

#Weight vector w. The inverse covariance is multiplied by the difference of the means.
	w = numpy.linalg.inv(S) @ (mu1 - mu0)

#Threshold for equal priors. It is half of w times the sum of the means, which puts the boundary halfway between the two means.
	tau = 0.5 * w @ (mu0 + mu1)

#Projects every measurement onto w and subtracts the threshold. This is the same number as the log likelihood ratio when both covariances are equal.
	return x @ w - tau


def roc_curve_from_scores(s0, s1):
	#Builds the ROC curve by sweeping a threshold over the pooled scores, returns pfa, pd and the area under the curve

#Converts both sets of scores into 1D arrays that accept decimals
	s0 = numpy.ravel(numpy.asarray(s0, dtype=float))
	s1 = numpy.ravel(numpy.asarray(s1, dtype=float))

#Prevents the function from operating on an empty set of scores
	if len(s0) == 0 or len(s1) == 0:
		raise ValueError("s0 and s1 cannot be empty")

#Pools the scores into one array. Labels mark which hypothesis each score came from, 0 for H0 and 1 for H1.
	scores = numpy.concatenate((s0, s1))
	labels = numpy.concatenate((numpy.zeros(len(s0)), numpy.ones(len(s1))))

#Sorts the pooled scores from largest to smallest. Each score is used as a threshold, and we decide H1 for every score at or above it.
	order = numpy.argsort(-scores, kind="stable")
	scores = scores[order]
	labels = labels[order]

#Counts the detections and false alarms as the threshold moves down past each score
	detections = numpy.cumsum(labels)
	false_alarms = numpy.cumsum(1 - labels)

#Ties: scores that are equal must switch to H1 at the same threshold. We keep only the last position of each group of equal scores, so a tie gives one point instead of a staircase that depends on the sort order.
	last_of_group = numpy.append(scores[1:] != scores[:-1], True)
	detections = detections[last_of_group]
	false_alarms = false_alarms[last_of_group]

#Endpoints: a threshold above the largest score decides H0 for everything, so the curve starts at 0 for both. The smallest score decides H1 for everything, so the last point is already 1 for both.
	pd = numpy.concatenate(([0.0], detections / len(s1)))
	pfa = numpy.concatenate(([0.0], false_alarms / len(s0)))

#Area under the curve using the trapezoid rule between each pair of points
	auc = numpy.sum((pfa[1:] - pfa[:-1]) * (pd[1:] + pd[:-1]) / 2)

	return pfa, pd, auc


def q_function(x):
	#Gaussian tail probability Q(x), carried from MP2

#The Q function can be written using the complementary error function. This avoids numerical integration.
	return 0.5 * scipy.special.erfc(numpy.asarray(x, dtype=float) / numpy.sqrt(2))


def empirical_error_rate(decisions, truth):
	#Fraction of decisions that do not match the true hypothesis

#Converts both inputs into integer arrays so True and False compare the same as 1 and 0
	decisions = numpy.asarray(decisions).astype(int)
	truth = numpy.asarray(truth).astype(int)

#Checks that every decision has a matching true hypothesis
	if decisions.shape != truth.shape:
		raise ValueError("decisions and truth must have the same shape.")

#Prevents the function from operating on an empty array
	if decisions.size == 0:
		raise ValueError("decisions cannot be empty")

#Counts the wrong decisions and divides by the total number of decisions
	return float(numpy.mean(decisions != truth))


def eclipse_fraction(h_km, beta, r_e_km=6378.0):
	#Fraction of a circular orbit spent in the Earth's shadow, using a cylindrical shadow. beta is the sun beta angle in radians and can be an array. The default Earth radius is the 6378 km used in our CDR.

#Orbit radius, the distance from the center of the Earth to the spacecraft
	r = r_e_km + h_km

#Cosine of the half angle of the part of the orbit that is inside the shadow
	arg = numpy.sqrt(h_km**2 + 2 * r_e_km * h_km) / (r * numpy.cos(beta))

#When the cosine reaches 1 the orbit never enters the shadow. Capping it at 1 makes the half angle 0 instead of an error.
	half_angle = numpy.arccos(numpy.minimum(arg, 1))

#The spacecraft moves around a circular orbit at a constant rate, so the fraction of time in shadow is the shadow arc divided by the full circle
	return half_angle / numpy.pi


def orbital_period_min(h_km, r_e_km=6378.0, mu=398600.4418):
	#Period of a circular orbit in minutes from Kepler's third law. The defaults are the Earth radius and gravitational parameter used in our CDR.

#Orbit radius, the distance from the center of the Earth to the spacecraft
	r = r_e_km + h_km

#Kepler's third law gives the period in seconds, and dividing by 60 gives minutes
	return 2 * numpy.pi * numpy.sqrt(r**3 / mu) / 60


def random_unit_vectors(n, rng):
	#Uniform random sun directions, the model for tumbling and Datalink. Returns an (n, 3) array.

#A 3D standard normal vector points in a uniformly random direction, so dividing it by its length gives a uniform unit vector
	v = rng.standard_normal((n, 3))
	return v / numpy.linalg.norm(v, axis=1, keepdims=True)


def face_powers(s, normals, p_faces):
	#Cosine law power of every face for every sun direction. s is (n, 3) or one (3,) direction, normals and p_faces come from the face table. Returns one column per face.

#A negative cosine means the sun is behind the face, so that face makes 0 W
	return p_faces * numpy.maximum(s @ normals.T, 0.0)


def sun_pointing_vectors(n, sigma, phi_star, rng):
	#Sun directions while sun pointing: the best angle phi_star from +X in the XY plane plus independent N(0, sigma^2) errors out of and inside the plane. sigma and phi_star are in radians. Returns an (n, 3) array.

#d_theta is drawn before d_phi. Changing this order changes every simulated number after it.
	d_theta = rng.normal(0.0, sigma, n)
	d_phi = rng.normal(0.0, sigma, n)
	phi = phi_star + d_phi
	c = numpy.cos(d_theta)
	return numpy.column_stack((c * numpy.cos(phi), c * numpy.sin(phi), numpy.sin(d_theta)))


def mean_and_se(x):
	#Monte Carlo mean of x and its standard error s / sqrt(N)
	return numpy.mean(x), numpy.std(x, ddof=1) / numpy.sqrt(len(x))


def cov_and_se(x, y):
	#Monte Carlo covariance of x and y and its standard error. cov_and_se(x, x) gives the variance.
	prod = (x - numpy.mean(x)) * (y - numpy.mean(y))
	return numpy.sum(prod) / (len(x) - 1), numpy.std(prod, ddof=1) / numpy.sqrt(len(x))


#Every row printed by check_table, so Step 8 can put all the checks in one table
CHECK_LOG = []


def check_table(title, rows):
	#Prints analytic against simulated values. Each row is (name, analytic, simulated, se).
	#A row prints False when the difference is more than 3 standard errors. Check the derivation first, then the simulation.
	print(title)
	print("Quantity                   Analytic      Simulated     Difference    SE           Within 3 SE")
	for name, analytic, simulated, se in rows:
		CHECK_LOG.append((title.strip(), name, analytic, simulated, se))
		diff = simulated - analytic
		print(name.ljust(26), str(round(analytic, 6)).ljust(13), str(round(simulated, 6)).ljust(13), str(round(diff, 6)).ljust(13), str(round(se, 6)).ljust(12), abs(diff) <= 3 * se)
