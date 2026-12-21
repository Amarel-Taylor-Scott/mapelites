# Attribution and Prior Art

`mapelites` is an MIT-licensed, deterministic numpy implementation maintained by Taylor Scott Amarel (`@Amarel-Taylor-Scott`).

## Foundational Research and Prior Art

- **Mouret, J.-B. and Clune, J. (2015)**: *"Illuminating search spaces by mapping elites"* (arXiv:1504.04909). Introduced the MAP-Elites algorithm, behavior-space illumination, and elitist grid archives implemented by this library.
- **Pugh, J. K., Soros, L. B., and Stanley, K. O. (2016)**: *"Quality Diversity: A New Frontier for Evolutionary Computation"* (Frontiers in Robotics and AI). Formalized the Quality-Diversity (QD) problem class, coverage, and QD-score metrics.
- **Vassiliades, V., Chatzilygeroudis, K., and Mouret, J.-B. (2018)**: *"Using Centroidal Voronoi Tessellations to Scale Up the Multidimensional Archive of Phenotypic Elites Algorithm"* (IEEE TEVC). Cited in the README limitations for high-dimensional CVT-MAP-Elites extensions outside this library's binned-grid scope.
- **NumPy (Harris et al., 2020)**: Sole third-party runtime dependency used for seeded RNG (`np.random.default_rng`) and vectorized genome operations.

## Ecosystem Links

- Multi-Silo Org Brain generator: [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator)
- Free Teleion Labs Multi-Silo Org Brain and 0-100 Org Grader: [teleionlabs.com](https://teleionlabs.com/) | [app.teleionlabs.com/grader](https://app.teleionlabs.com/grader)

## License

MIT License. See [LICENSE](LICENSE).
