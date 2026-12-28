// Phase 1B: synchronized fixed verifier replay, then real target-verified generation.
#include "generate.hpp"
#include <cstdlib>

Probe phase1b;

int main(int argc, char ** argv) {
    try {
        bool deep = argc == 3 && string(argv[1]) == "--smoke4k";
        bool smoke = deep || (argc == 3 && string(argv[1]) == "--smoke");
        bool launcher = argc == 2 && string(argv[1]) == "--verified";
        check(launcher || smoke, "extract the ZIP and start RUN-NUC.bat");
        string path;
        if (launcher) {
            ifstream selected("model.tmp", ios::binary);
            check(selected && getline(selected,path) && !path.empty(), "missing verified model path");
            selected.close();
            check(remove("model.tmp") == 0, "cannot clear temporary model path");
        } else {
            path = argv[2];
        }
        // ATE_SHORTCUT=1 only builds the word table; the mode decides whether a call uses it.
        const pair<const char *, const char *> env[] = {
            {"ATE_SHORTCUT","1"}, {"ATE_SHORTCUT_BEST", smoke ? "64" : "4000"},  // the fake model has 512 words
            {"ATE_ENGLISH","0"}, {"ATE_TIMING","0"}, {"ATE_GEMV","0"}, {"ATE_PACK","0"}, {"ATE_ATTN","0"}};
        for (const auto & [key, value] : env) {
#ifdef _WIN32
            check(_putenv_s(key,value)==0, "cannot reset runtime environment");
#else
            check(setenv(key,value,1)==0, "cannot reset runtime environment");
#endif
        }
        auto report = output("SUMMARY.txt");
        cout << fixed << setprecision(2);
        report << fixed << setprecision(2);
        if (smoke) report << "SMOKE TEST ON RANDOM WEIGHTS. INVALID AS A NUC SPEED RESULT.\n";
        auto total = Clock::now();
        cout << "Loading local CPU model..." << endl;
        Engine engine(smoke);
        if (deep) {
            engine.depth = 4096;
            engine.prefix = 3072;
        }
        engine.load(path.c_str());
        report << "Load and initialize: " << elapsed(total) << " ms.\n";
        Trial trial(engine, report);
        trial.run();
        Generation gen(trial);
        gen.run();
        report << "Elapsed including initialization and diagnostics: " << elapsed(total)/60000 << " min.\n";
        report << "COMPLETE" << endl;
        cout << "Finished. See SUMMARY.txt." << endl;
        return 0;
    } catch (const exception & error) {
        cerr << "ERROR: " << error.what() << endl;
        cout << "Stopped: " << error.what() << endl;
        return 1;
    }
}
