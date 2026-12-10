package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
)

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintf(os.Stderr, "onnxdiag: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string, stdout, stderr io.Writer) (err error) {
	flags := flag.NewFlagSet("onnxdiag", flag.ContinueOnError)
	flags.SetOutput(stderr)

	var (
		modelPath  string
		goldenPath string
	)

	flags.StringVar(&modelPath, "model", "", "path to ONNX model file")
	flags.StringVar(&goldenPath, "golden", "", "optional path to golden reference JSON file")
	if err = flags.Parse(args); err != nil {
		return err
	}

	if modelPath == "" {
		return fmt.Errorf("-model flag is required")
	}

	var analyzer *Analyzer
	if analyzer, err = NewAnalyzer(); err != nil {
		return err
	}

	var report *Report
	if report, err = analyzer.AnalyzeFile(context.Background(), modelPath, goldenPath); err != nil {
		return err
	}

	return report.Render(stdout)
}
